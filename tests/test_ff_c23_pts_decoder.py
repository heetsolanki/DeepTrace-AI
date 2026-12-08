import csv
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from research.align_ff_c23_v1 import (
    ScopeValidationError,
    VideoPathError,
    validate_pilot_inputs,
)
from research.ff_c23_pts_decoder import (
    PtsIssueCode,
    PyAVDecodeError,
    PyAVPtsDecoder,
    PtsSequenceError,
    PyAVUnavailableError,
    UnsafeVideoInputError,
)


class FakeFrame:
    def __init__(self, pts, time_base=None):
        self.pts = pts
        self.time_base = time_base


class FakeCodecContext:
    name = "h264"
    width = 640
    height = 360


class FakeStream:
    index = 0
    codec_context = FakeCodecContext()
    average_rate = Fraction(25, 1)
    base_rate = Fraction(25, 1)

    def __init__(self, frames, *, time_base=Fraction(1, 1000),
                 start_time=0, reported_frames=None):
        self.time_base = time_base
        self.start_time = start_time
        self.frames = (
            len(frames) if reported_frames is None else reported_frames
        )
        self._decoded_frames = frames


class FakeStreams:
    def __init__(self, stream):
        self.video = [stream]


class FakeContainer:
    def __init__(self, frames, *, time_base=Fraction(1, 1000),
                 start_time=0, container_start_time=None,
                 reported_frames=None, decode_error=None):
        self.stream = FakeStream(
            frames,
            time_base=time_base,
            start_time=start_time,
            reported_frames=reported_frames,
        )
        self.streams = FakeStreams(self.stream)
        self.start_time = container_start_time
        self.decode_error = decode_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def decode(self, stream):
        if self.decode_error is not None:
            raise self.decode_error
        yield from stream._decoded_frames


class FFPTSDecoderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        root = Path(self.temp_dir.name)
        self.video_root = root / "videos"
        (self.video_root / "original").mkdir(parents=True)
        (self.video_root / "faceswap").mkdir(parents=True)
        (self.video_root / "original" / "001.mp4").write_bytes(
            b"synthetic placeholder"
        )
        (self.video_root / "faceswap" / "001.mp4").write_bytes(
            b"synthetic placeholder"
        )
        self.manifest_path = root / "development_manifest.csv"
        fields = [
            "record_id",
            "original_dataset",
            "source",
            "binary_label",
            "detailed_category",
            "video_id",
            "component_id",
            "frame_position",
            "frame_ordinal",
            "pair_group_id",
            "original_split",
            "proposed_split",
            "v4_proposed_split",
            "image_path",
            "generator_or_method",
        ]
        rows = [
            self._manifest_row(
                "original-record", "original/001.mp4", True, frame_position=1
            ),
            self._manifest_row(
                "fake-record", "faceswap/001.mp4", False, frame_position=1
            ),
        ]
        with self.manifest_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        self.pilot_inputs = validate_pilot_inputs(
            self.manifest_path, self.video_root, []
        )

    @staticmethod
    def _manifest_row(record_id, video_id, original, *, frame_position):
        return {
            "record_id": record_id,
            "original_dataset": "FaceForensics++ C23",
            "source": "ff_c23_original" if original else "ff_c23_faceswap",
            "binary_label": "1" if original else "0",
            "detailed_category": "real" if original else "ai_manipulated",
            "video_id": video_id,
            "component_id": "001_002",
            "frame_position": str(frame_position),
            "frame_ordinal": "00",
            "pair_group_id": "pair_001",
            "original_split": "train",
            "proposed_split": "development_train",
            "v4_proposed_split": "development_train",
            "image_path": f"development_frames/{record_id}.jpg",
            "generator_or_method": "not_applicable" if original else "FaceSwap",
        }

    def decoder(self, container):
        return PyAVPtsDecoder(
            self.video_root,
            self.pilot_inputs.snapshot.manifest_sha256,
            opener=lambda path, mode="r": container,
        )

    def decode(self, frames, **kwargs):
        container = FakeContainer(frames, **kwargs)
        return self.decoder(container).decode_video(
            self.pilot_inputs, "original/001.mp4"
        )

    def test_rational_pts_conversion_is_exact(self):
        sequence = self.decode(
            [FakeFrame(3003)],
            time_base=Fraction(1, 90000),
            start_time=0,
        )
        self.assertEqual(
            sequence.frames[0].absolute_presentation_time,
            Fraction(1001, 30000),
        )
        self.assertEqual(sequence.frames[0].time_base, Fraction(1, 90000))

    def test_nonzero_stream_start_time_is_preserved(self):
        sequence = self.decode(
            [FakeFrame(90000), FakeFrame(180000)],
            time_base=Fraction(1, 90000),
            start_time=90000,
        )
        self.assertEqual(sequence.stream_metadata.stream_start_pts, 90000)
        self.assertEqual(sequence.frames[0].file_relative_time, Fraction(0))
        self.assertEqual(sequence.frames[1].file_relative_time, Fraction(1))
        self.assertEqual(sequence.start_time_source, "stream_start_pts")

    def test_frame_time_base_different_from_stream_time_base(self):
        sequence = self.decode(
            [
                FakeFrame(200, Fraction(1, 2000)),
                FakeFrame(400, Fraction(1, 2000)),
            ],
            time_base=Fraction(1, 1000),
            start_time=100,
        )
        self.assertEqual(
            sequence.frames[0].absolute_presentation_time, Fraction(1, 10)
        )
        self.assertEqual(sequence.frames[0].file_relative_time, Fraction(0))
        self.assertEqual(
            sequence.frames[1].file_relative_time, Fraction(1, 10)
        )

    def test_variable_frame_rate_intervals_are_retained(self):
        sequence = self.decode(
            [FakeFrame(0), FakeFrame(40), FakeFrame(120)],
            time_base=Fraction(1, 1000),
            start_time=0,
        )
        self.assertTrue(sequence.variable_frame_rate)
        self.assertEqual(
            [frame.local_frame_interval for frame in sequence.frames],
            [Fraction(1, 25), Fraction(2, 25), Fraction(2, 25)],
        )

    def test_missing_pts_is_reported_and_blocks_binding(self):
        sequence = self.decode(
            [FakeFrame(0), FakeFrame(None), FakeFrame(80)],
            time_base=Fraction(1, 1000),
            start_time=0,
        )
        self.assertIn(
            PtsIssueCode.MISSING_PTS,
            {issue.code for issue in sequence.issues},
        )
        self.assertFalse(sequence.valid_for_alignment)
        with self.assertRaises(PtsSequenceError):
            sequence.bind_records(
                [
                    record
                    for record in self.pilot_inputs.snapshot.ff_c23_records
                    if record.video_id == "original/001.mp4"
                ]
            )

    def test_duplicate_pts_is_reported(self):
        sequence = self.decode(
            [FakeFrame(0), FakeFrame(40), FakeFrame(40)],
            time_base=Fraction(1, 1000),
            start_time=0,
        )
        duplicate_indices = {
            issue.frame_index
            for issue in sequence.issues
            if issue.code is PtsIssueCode.DUPLICATE_PTS
        }
        self.assertEqual(duplicate_indices, {1, 2})
        self.assertFalse(sequence.valid_for_alignment)

    def test_nonmonotonic_pts_is_reported(self):
        sequence = self.decode(
            [FakeFrame(0), FakeFrame(80), FakeFrame(40)],
            time_base=Fraction(1, 1000),
            start_time=0,
        )
        self.assertIn(
            PtsIssueCode.NONMONOTONIC_PTS,
            {issue.code for issue in sequence.issues},
        )
        self.assertFalse(sequence.valid_for_alignment)

    def test_frame_index_binds_to_exact_manifest_record(self):
        sequence = self.decode(
            [FakeFrame(0), FakeFrame(40), FakeFrame(80)],
            time_base=Fraction(1, 1000),
            start_time=0,
        )
        record = next(
            record
            for record in self.pilot_inputs.snapshot.ff_c23_records
            if record.video_id == "original/001.mp4"
        )
        bound = sequence.bind_records([record])
        self.assertEqual(bound[0].record_id, "original-record")
        self.assertEqual(bound[0].frame_index, 1)
        self.assertEqual(bound[0].pts, 40)
        self.assertEqual(bound[0].time_base, Fraction(1, 1000))

    def test_frame_record_assignment_mismatch_is_rejected(self):
        sequence = self.decode(
            [FakeFrame(0), FakeFrame(40), FakeFrame(80)],
            time_base=Fraction(1, 1000),
            start_time=0,
        )
        record = next(
            record
            for record in self.pilot_inputs.snapshot.ff_c23_records
            if record.video_id == "original/001.mp4"
        )
        from dataclasses import replace

        with self.assertRaises(UnsafeVideoInputError):
            sequence.bind_records([replace(record, frame_position=2)])

    def test_decoder_failure_is_reported_clearly(self):
        container = FakeContainer([], decode_error=RuntimeError("synthetic failure"))
        with self.assertRaisesRegex(PyAVDecodeError, "synthetic failure"):
            self.decoder(container).decode_video(
                self.pilot_inputs, "original/001.mp4"
            )

    def test_missing_pyav_blocks_before_opening_a_video(self):
        with (
            patch(
                "research.ff_c23_pts_decoder.importlib.util.find_spec",
                return_value=None,
            ),
        ):
            decoder = PyAVPtsDecoder(
                self.video_root,
                self.pilot_inputs.snapshot.manifest_sha256,
            )
            with self.assertRaises(PyAVUnavailableError):
                decoder.decode_video(
                    self.pilot_inputs, "original/001.mp4"
                )

    def test_only_allowlisted_development_video_can_be_decoded(self):
        opened = []
        decoder = PyAVPtsDecoder(
            self.video_root,
            self.pilot_inputs.snapshot.manifest_sha256,
            opener=lambda path, mode="r": opened.append(path),
        )
        with self.assertRaises(UnsafeVideoInputError):
            decoder.decode_video(self.pilot_inputs, "../holdout/secret.mp4")
        self.assertEqual(opened, [])

    def test_holdout_manifest_is_rejected_before_decoder_access(self):
        row = self._manifest_row(
            "test-record", "original/001.mp4", True, frame_position=1
        )
        row["original_split"] = "test"
        row["v4_proposed_split"] = "test"
        with self.manifest_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        with self.assertRaises(ScopeValidationError):
            validate_pilot_inputs(self.manifest_path, self.video_root, [])

    def test_traversal_path_is_rejected_before_decoder_access(self):
        rows = [
            self._manifest_row(
                "original-record", "../escape/001.mp4", True, frame_position=1
            ),
            self._manifest_row(
                "fake-record", "faceswap/001.mp4", False, frame_position=1
            ),
        ]
        fields = list(rows[0])
        with self.manifest_path.open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaises(VideoPathError):
            validate_pilot_inputs(self.manifest_path, self.video_root, [])

    def test_unapproved_manifest_hash_is_rejected(self):
        opened = []
        decoder = PyAVPtsDecoder(
            self.video_root,
            "0" * 64,
            opener=lambda path, mode="r": opened.append(path),
        )
        with self.assertRaises(UnsafeVideoInputError):
            decoder.decode_video(
                self.pilot_inputs, "original/001.mp4"
            )
        self.assertEqual(opened, [])

    def test_metadata_serialization_is_deterministic(self):
        first = self.decode(
            [FakeFrame(0), FakeFrame(40), FakeFrame(80)],
            time_base=Fraction(1, 1000),
            start_time=0,
        )
        second = self.decode(
            [FakeFrame(0), FakeFrame(40), FakeFrame(80)],
            time_base=Fraction(1, 1000),
            start_time=0,
        )
        self.assertEqual(first.serialize(), second.serialize())
        self.assertTrue(first.serialize().endswith("\n"))

    def test_container_start_time_is_distinct_from_stream_pts(self):
        sequence = self.decode(
            [FakeFrame(1000)],
            time_base=Fraction(1, 1000),
            start_time=1000,
            container_start_time=5_000_000,
        )
        self.assertEqual(sequence.container_start_time, Fraction(5))
        self.assertEqual(sequence.stream_metadata.stream_start_pts, 1000)
        self.assertEqual(sequence.effective_file_start_time, Fraction(1))


if __name__ == "__main__":
    unittest.main()
