import csv
import os
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from research.align_ff_c23_v1 import (
    AlignmentConfig,
    AlignmentStatus,
    DatasetRecord,
    DecoderStatus,
    EvidenceAttestation,
    FrameTimestamp,
    MappingValidationError,
    RelationshipResolution,
    ScopeValidationError,
    SourceMappingEvidence,
    SynchronizationEvidence,
    VideoAllowlistEntry,
    VideoPathError,
    align_relationship,
    build_video_allowlist,
    load_development_manifest,
    preflight_pts_decoder,
    resolve_source_mappings,
    serialize_alignment_records,
    source_mapping_evidence_digest,
    synchronization_evidence_digest,
    validate_pilot_inputs,
    validate_video_paths,
)

class SyntheticEvidenceAuthority:
    """Test-only trust service for narrowly defined synthetic fixtures."""

    def attest_source_mapping(self, evidence, records):
        if (
            evidence.evidence_type != "dataset_provenance"
            or evidence.evidence_reference != "synthetic fixture provenance"
            or {
                record.video_id for record in records
            }
            != {
                evidence.original_video_id,
                evidence.manipulated_video_id,
            }
        ):
            return None
        return EvidenceAttestation(
            evidence_sha256=source_mapping_evidence_digest(evidence),
            authority_id="synthetic-test-authority",
        )

    def attest_synchronization(self, evidence):
        if (
            evidence.evidence_type != "verified_timeline"
            or not evidence.evidence_id.startswith("sync-")
            or evidence.offset_to_source_time is None
        ):
            return None
        return EvidenceAttestation(
            evidence_sha256=synchronization_evidence_digest(evidence),
            authority_id="synthetic-test-authority",
        )


class MappingOnlyEvidenceAuthority(SyntheticEvidenceAuthority):
    def __init__(self):
        self.checked_video_ids: list[str] = []

    def attest_synchronization(self, evidence):
        self.checked_video_ids.append(evidence.video_id)
        return None


TEST_EVIDENCE_AUTHORITY = SyntheticEvidenceAuthority()


def video_record(
    record_id,
    video_id,
    *,
    original,
    frame_position=0,
    split="development_train",
    component_id="001_002",
    method="not_applicable",
):
    source = "ff_c23_original" if original else "ff_c23_faceswap"
    return DatasetRecord(
        record_id=record_id,
        original_dataset="FaceForensics++ C23",
        source=source,
        binary_label=1 if original else 0,
        detailed_category="real" if original else "ai_manipulated",
        video_id=video_id,
        component_id=component_id,
        frame_position=frame_position,
        frame_ordinal="00",
        pair_group_id="pair_001",
        original_split="train",
        development_split=split,
        image_path=f"metadata-only/{record_id}.jpg",
        generator_or_method=method,
    )


def mapping_evidence(
    *,
    original_video_id="original/001.mp4",
    manipulated_video_id="faceswap/001.mp4",
    component_id="001_002",
    split="development_train",
    verified=True,
    evidence_type="dataset_provenance",
):
    return SourceMappingEvidence(
        mapping_id="map-001",
        original_video_id=original_video_id,
        manipulated_video_id=manipulated_video_id,
        source_video_id="source-001",
        component_id=component_id,
        development_split=split,
        manipulation_method="FaceSwap",
        evidence_type=evidence_type,
        evidence_reference="synthetic fixture provenance",
        verified=verified,
    )


def relationship(mapping=None, *, records=None):
    records = records or [
        video_record("orig-record", "original/001.mp4", original=True),
        video_record(
            "fake-record",
            "faceswap/001.mp4",
            original=False,
            method="FaceSwap",
        ),
    ]
    return resolve_source_mappings(
        records, [mapping or mapping_evidence()]
    )[0]


def frame(record_id, video_id, frame_index, pts, *, time_base=Fraction(1, 1000),
          start_pts=0, interval=Fraction(1, 25)):
    return FrameTimestamp(
        record_id=record_id,
        video_id=video_id,
        frame_index=frame_index,
        pts=pts,
        time_base=time_base,
        stream_start_pts=start_pts,
        local_frame_interval=interval,
    )


def sync(video_id, offset=Fraction(0), *, verified=True):
    return SynchronizationEvidence(
        video_id=video_id,
        offset_to_source_time=offset,
        evidence_id=f"sync-{video_id}",
        evidence_type="verified_timeline",
        verified=verified,
    )


def align(
    original_frames,
    manipulated_frames,
    *,
    source_mapping=None,
    original_sync=None,
    manipulated_sync=None,
    config=AlignmentConfig(),
    evidence_authority=TEST_EVIDENCE_AUTHORITY,
    dataset_records_override=None,
    relationship_override=None,
    source_manifest_hash_override=None,
):
    source_mapping = source_mapping or mapping_evidence()
    dataset_records = []
    for frames, video_id, original, method in (
        (
            original_frames,
            source_mapping.original_video_id,
            True,
            "not_applicable",
        ),
        (
            manipulated_frames,
            source_mapping.manipulated_video_id,
            False,
            source_mapping.manipulation_method,
        ),
    ):
        if not frames:
            dataset_records.append(
                video_record(
                    f"missing-{video_id}",
                    video_id,
                    original=original,
                    method=method,
                )
            )
        for observed_frame in frames:
            dataset_records.append(
                video_record(
                    observed_frame.record_id,
                    video_id,
                    original=original,
                    frame_position=observed_frame.frame_index,
                    method=method,
                )
            )
    if dataset_records_override is not None:
        dataset_records = dataset_records_override
    with tempfile.TemporaryDirectory() as temp_dir:
        manifest_path = Path(temp_dir) / "manifest.csv"
        _write_manifest_for_records(manifest_path, dataset_records)
        snapshot = load_development_manifest(manifest_path)
        approved_records = snapshot.ff_c23_records
        with patch(
            "research.align_ff_c23_v1._TRUSTED_EVIDENCE_AUTHORITY",
            evidence_authority,
        ):
            resolved_relationship = relationship_override
            if resolved_relationship is None:
                resolved_relationship = resolve_source_mappings(
                    approved_records, [source_mapping]
                )[0]
            return align_relationship(
                resolved_relationship,
                original_frames,
                manipulated_frames,
                original_sync or sync("original/001.mp4"),
                manipulated_sync or sync("faceswap/001.mp4"),
                source_manifest_hash_override or snapshot.manifest_sha256,
                approved_records,
                config=config,
                manifest_snapshot=snapshot,
            )


def _write_manifest_for_records(path, records):
    rows = []
    for record in sorted(records, key=lambda item: item.record_id):
        rows.append(
            {
                "record_id": record.record_id,
                "original_dataset": record.original_dataset,
                "source": record.source,
                "binary_label": str(record.binary_label),
                "detailed_category": record.detailed_category,
                "video_id": record.video_id,
                "component_id": record.component_id,
                "frame_position": (
                    "" if record.frame_position is None else str(record.frame_position)
                ),
                "frame_ordinal": record.frame_ordinal,
                "pair_group_id": record.pair_group_id,
                "original_split": record.original_split,
                "proposed_split": record.development_split,
                "v4_proposed_split": record.development_split,
                "image_path": record.image_path,
                "generator_or_method": record.generator_or_method,
            }
        )
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def manifest_row(record_id, *, original, video_id, method):
    return {
        "record_id": record_id,
        "original_dataset": "FaceForensics++ C23",
        "source": "ff_c23_original" if original else "ff_c23_faceswap",
        "binary_label": "1" if original else "0",
        "detailed_category": "real" if original else "ai_manipulated",
        "video_id": video_id,
        "component_id": "001_002",
        "frame_position": "10",
        "frame_ordinal": "00",
        "original_split": "train",
        "proposed_split": "development_train",
        "v4_proposed_split": "development_train",
        "image_path": f"development_frames/{record_id}.jpg",
        "generator_or_method": method,
        "pair_group_id": "pair_001",
    }


class FFAlignmentSyntheticTests(unittest.TestCase):
    def test_development_manifest_loads_and_builds_allowlist(self):
        fields = list(manifest_row(
            "original-0",
            original=True,
            video_id="original/001.mp4",
            method="not_applicable",
        ))
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerow(
                    manifest_row(
                        "original-0",
                        original=True,
                        video_id="original/001.mp4",
                        method="not_applicable",
                    )
                )
                writer.writerow(
                    manifest_row(
                        "fake-0",
                        original=False,
                        video_id="faceswap/001.mp4",
                        method="FaceSwap",
                    )
                )
            snapshot = load_development_manifest(manifest)
        allowlist = build_video_allowlist(snapshot.ff_c23_records)
        self.assertEqual(len(snapshot.ff_c23_records), 2)
        self.assertEqual(len(snapshot.manifest_sha256), 64)
        self.assertEqual(
            [entry.video_id for entry in allowlist],
            ["faceswap/001.mp4", "original/001.mp4"],
        )

    def test_same_fps_with_verified_source_time_mapping(self):
        result = align(
            [frame("o0", "original/001.mp4", 50, 2000)],
            [frame("m0", "faceswap/001.mp4", 50, 2000)],
            source_mapping=mapping_evidence(verified=False),
            original_sync=sync("original/001.mp4", verified=False),
            manipulated_sync=sync("faceswap/001.mp4", verified=False),
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.VERIFIED_EXACT.value
        )
        self.assertEqual(
            result[0].source_mapping_authority_id,
            "synthetic-test-authority",
        )
        self.assertTrue(result[0].original_sync_attestation_sha256)
        self.assertTrue(result[0].manipulated_sync_attestation_sha256)

    def test_self_asserted_verification_flags_are_not_sufficient(self):
        result = align(
            [frame("o0", "original/001.mp4", 50, 2000)],
            [frame("m0", "faceswap/001.mp4", 50, 2000)],
            evidence_authority=None,
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.UNRESOLVED.value
        )
        self.assertEqual(
            result[0].unmatched_reason,
            "independent_source_mapping_authority_missing",
        )

    def test_forged_relationship_verified_flag_is_rechecked(self):
        evidence = mapping_evidence(verified=True)
        result = align(
            [frame("o0", "original/001.mp4", 50, 2000)],
            [frame("m0", "faceswap/001.mp4", 50, 2000)],
            source_mapping=evidence,
            evidence_authority=None,
            relationship_override=RelationshipResolution(
                evidence=evidence,
                mapping_verified=True,
                reason="caller claims verified",
            ),
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.UNRESOLVED.value
        )

    def test_arbitrary_evidence_label_cannot_verify_a_pair(self):
        result = align(
            [frame("o0", "original/001.mp4", 50, 2000)],
            [frame("m0", "faceswap/001.mp4", 50, 2000)],
            source_mapping=mapping_evidence(
                evidence_type="independently_verified_by_caller"
            ),
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.UNRESOLVED.value
        )

    def test_self_asserted_synchronization_flags_are_not_sufficient(self):
        authority = MappingOnlyEvidenceAuthority()
        result = align(
            [frame("o0", "original/001.mp4", 50, 2000)],
            [frame("m0", "faceswap/001.mp4", 50, 2000)],
            evidence_authority=authority,
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.UNRESOLVED.value
        )
        self.assertEqual(
            result[0].unmatched_reason,
            "independent_synchronization_attestation_missing_or_invalid",
        )
        self.assertEqual(
            authority.checked_video_ids,
            ["original/001.mp4", "faceswap/001.mp4"],
        )

    def test_different_fps_with_matching_source_timestamps(self):
        original = frame(
            "o0", "original/001.mp4", 50, 2000,
            time_base=Fraction(1, 1000), interval=Fraction(1, 25),
        )
        manipulated = frame(
            "m0", "faceswap/001.mp4", 60, 2000,
            time_base=Fraction(1, 1000), interval=Fraction(1, 30),
        )
        result = align([original], [manipulated])
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.VERIFIED_EXACT.value
        )
        self.assertNotEqual(
            result[0].original_frame_index,
            result[0].manipulated_frame_index,
        )

    def test_known_start_time_offset_aligns_on_source_timeline(self):
        result = align(
            [frame("o0", "original/001.mp4", 50, 2000)],
            [frame("m0", "faceswap/001.mp4", 25, 1000)],
            manipulated_sync=sync("faceswap/001.mp4", Fraction(1)),
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.VERIFIED_EXACT.value
        )
        self.assertEqual(result[0].manipulated_source_relative_time, "2/1")

    def test_unknown_synchronization_offset_is_unresolved(self):
        result = align(
            [frame("o0", "original/001.mp4", 10, 1000)],
            [frame("m0", "faceswap/001.mp4", 10, 1000)],
            manipulated_sync=SynchronizationEvidence(
                video_id="faceswap/001.mp4",
                offset_to_source_time=None,
                evidence_id="",
                evidence_type="unknown",
                verified=False,
            ),
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.UNRESOLVED.value
        )
        self.assertEqual(
            result[0].unmatched_reason,
            "independent_synchronization_attestation_missing_or_invalid",
        )

    def test_variable_frame_rate_uses_local_intervals(self):
        original = frame(
            "o0", "original/001.mp4", 10, 1000,
            interval=Fraction(1, 10),
        )
        manipulated = frame(
            "m0", "faceswap/001.mp4", 17, 1080,
            interval=Fraction(1, 12),
        )
        result = align([original], [manipulated])
        self.assertEqual(
            result[0].alignment_status,
            AlignmentStatus.VERIFIED_APPROXIMATE.value,
        )
        self.assertEqual(result[0].nearest_frame_tolerance, "139/1500")

    def test_missing_manipulated_frame_is_reported_unresolved(self):
        result = align(
            [frame("o0", "original/001.mp4", 10, 1000)],
            [],
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.UNRESOLVED.value
        )
        self.assertEqual(
            result[0].unmatched_reason, "no_manipulated_frames_available"
        )

    def test_missing_pts_cannot_be_bypassed_by_a_valid_candidate(self):
        result = align(
            [frame("o0", "original/001.mp4", 0, 1000)],
            [
                frame("m0", "faceswap/001.mp4", 0, None),
                frame("m1", "faceswap/001.mp4", 1, 1000),
            ],
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.UNRESOLVED.value
        )
        self.assertEqual(
            result[0].unmatched_reason,
            "missing_pts_in_candidate_stream",
        )
        self.assertEqual(result[0].manipulated_record_id, "")

    def test_duplicate_pts_are_ambiguous(self):
        result = align(
            [frame("o0", "original/001.mp4", 10, 1000)],
            [
                frame("m0", "faceswap/001.mp4", 10, 1000),
                frame("m1", "faceswap/001.mp4", 11, 1000),
            ],
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.UNRESOLVED.value
        )
        self.assertEqual(
            result[0].unmatched_reason,
            "duplicate_pts_in_candidate_stream",
        )

    def test_equidistant_nearest_frames_are_ambiguous(self):
        result = align(
            [frame("o0", "original/001.mp4", 0, 1000)],
            [
                frame("m0", "faceswap/001.mp4", 0, 900),
                frame("m1", "faceswap/001.mp4", 1, 1100),
            ],
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.UNRESOLVED.value
        )
        self.assertEqual(
            result[0].unmatched_reason,
            "equidistant_manipulated_frames_ambiguous",
        )

    def test_nonmonotonic_timestamps_fail_closed(self):
        result = align(
            [
                frame("o0", "original/001.mp4", 0, 1000),
                frame("o1", "original/001.mp4", 1, 900),
            ],
            [
                frame("m0", "faceswap/001.mp4", 0, 1000),
                frame("m1", "faceswap/001.mp4", 1, 1100),
            ],
        )
        self.assertEqual(
            [record.alignment_status for record in result],
            [AlignmentStatus.UNRESOLVED.value] * 2,
        )
        self.assertTrue(
            all(
                record.unmatched_reason
                == "nonmonotonic_pts_in_candidate_stream"
                for record in result
            )
        )

    def test_unknown_time_base_is_rejected(self):
        with self.assertRaises(TypeError):
            FrameTimestamp(
                record_id="o0",
                video_id="original/001.mp4",
                frame_index=0,
                pts=1000,
                time_base=None,
                stream_start_pts=0,
            )

    def test_unknown_frame_record_binding_is_rejected(self):
        with self.assertRaises(MappingValidationError):
            align(
                [frame("unlisted-original", "original/001.mp4", 0, 1000)],
                [frame("m0", "faceswap/001.mp4", 0, 1000)],
                dataset_records_override=[
                    video_record(
                        "listed-original",
                        "original/001.mp4",
                        original=True,
                        frame_position=0,
                    ),
                    video_record(
                        "m0",
                        "faceswap/001.mp4",
                        original=False,
                        frame_position=0,
                        method="FaceSwap",
                    ),
                ],
            )

    def test_manifest_hash_mismatch_is_rejected(self):
        with self.assertRaisesRegex(MappingValidationError, "manifest hash"):
            align(
                [frame("o0", "original/001.mp4", 0, 1000)],
                [frame("m0", "faceswap/001.mp4", 0, 1000)],
                source_manifest_hash_override="b" * 64,
            )

    def test_incomplete_manifest_record_binding_is_rejected(self):
        with self.assertRaisesRegex(MappingValidationError, "do not cover"):
            align(
                [frame("o0", "original/001.mp4", 0, 1000)],
                [frame("m0", "faceswap/001.mp4", 0, 1000)],
                dataset_records_override=[
                    video_record(
                        "o0",
                        "original/001.mp4",
                        original=True,
                        frame_position=0,
                    ),
                    video_record(
                        "o1",
                        "original/001.mp4",
                        original=True,
                        frame_position=1,
                    ),
                    video_record(
                        "m0",
                        "faceswap/001.mp4",
                        original=False,
                        frame_position=0,
                        method="FaceSwap",
                    ),
                ],
            )

    def test_incorrect_source_mapping_is_rejected(self):
        records = [
            video_record("o", "original/001.mp4", original=True),
            video_record(
                "m", "faceswap/001.mp4", original=False, component_id="003_004"
            ),
        ]
        with self.assertRaises(MappingValidationError):
            resolve_source_mappings(records, [mapping_evidence()])

    def test_filename_only_source_mapping_remains_unresolved(self):
        evidence = mapping_evidence(evidence_type="filename_and_component")
        result = relationship(evidence)
        self.assertFalse(result.mapping_verified)
        self.assertEqual(
            result.reason,
            "filename_or_position_is_insufficient_mapping_evidence",
        )
        aligned = align(
            [frame("o0", "original/001.mp4", 0, 1000)],
            [frame("m0", "faceswap/001.mp4", 0, 1000)],
            source_mapping=evidence,
        )
        self.assertEqual(
            aligned[0].alignment_status, AlignmentStatus.UNRESOLVED.value
        )

    def test_different_frame_indices_with_same_source_time_match(self):
        result = align(
            [frame("o0", "original/001.mp4", 34, 1200)],
            [frame("m0", "faceswap/001.mp4", 41, 1200)],
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.VERIFIED_EXACT.value
        )

    def test_same_frame_index_with_different_source_time_is_rejected(self):
        result = align(
            [frame("o0", "original/001.mp4", 34, 1000)],
            [frame("m0", "faceswap/001.mp4", 34, 2000)],
        )
        self.assertEqual(
            result[0].alignment_status, AlignmentStatus.REJECTED.value
        )
        self.assertEqual(
            result[0].exclusion_reason,
            "timestamp_outside_nearest_frame_tolerance",
        )

    def test_cross_split_relationship_is_rejected(self):
        records = [
            video_record(
                "o",
                "original/001.mp4",
                original=True,
                split="development_train",
            ),
            video_record(
                "m",
                "faceswap/001.mp4",
                original=False,
                split="development_validation",
                method="FaceSwap",
            ),
        ]
        with self.assertRaises(ScopeValidationError):
            resolve_source_mappings(records, [mapping_evidence()])

    def test_holdout_provenance_is_rejected_before_path_resolution(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "manifest.csv"
            fields = [
                "record_id", "original_dataset", "source", "binary_label",
                "detailed_category", "video_id", "component_id",
                "frame_position", "frame_ordinal", "original_split",
                "v4_proposed_split",
            ]
            row = {
                "record_id": "test-record",
                "original_dataset": "FaceForensics++ C23",
                "source": "ff_c23_original",
                "binary_label": "1",
                "detailed_category": "real",
                "video_id": "original/001.mp4",
                "component_id": "001_002",
                "frame_position": "0",
                "frame_ordinal": "00",
                "original_split": "test",
                "v4_proposed_split": "test",
            }
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                writer.writerow(row)
            with self.assertRaises(ScopeValidationError):
                validate_pilot_inputs(
                    manifest,
                    Path(temp_dir) / "does-not-exist",
                    [],
                )

    def test_path_traversal_is_rejected(self):
        entry = VideoAllowlistEntry(
            video_id="../outside.mp4",
            component_id="001_002",
            development_split="development_train",
            source="ff_c23_original",
            is_original=True,
            manipulation_method="not_applicable",
            record_ids=("record-1",),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(VideoPathError):
                validate_video_paths([entry], temp_dir)

    def test_ambiguous_path_aliases_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "sub").mkdir()
            (root / "sub" / "file.mp4").write_bytes(b"synthetic placeholder")
            entries = [
                VideoAllowlistEntry(
                    video_id=video_id,
                    component_id="001_002",
                    development_split="development_train",
                    source="ff_c23_original",
                    is_original=True,
                    manipulation_method="not_applicable",
                    record_ids=(f"record-{index}",),
                )
                for index, video_id in enumerate(
                    ("sub/./file.mp4", "sub/file.mp4")
                )
            ]
            with self.assertRaises(VideoPathError):
                validate_video_paths(entries, root)

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "root"
            root.mkdir()
            outside = Path(temp_dir) / "outside.mp4"
            outside.write_bytes(b"synthetic placeholder")
            link = root / "link.mp4"
            try:
                os.symlink(outside, link)
            except (OSError, NotImplementedError):
                self.skipTest("Symlink creation is not permitted on this host")
            entry = VideoAllowlistEntry(
                video_id="link.mp4",
                component_id="001_002",
                development_split="development_train",
                source="ff_c23_original",
                is_original=True,
                manipulation_method="not_applicable",
                record_ids=("record-1",),
            )
            with self.assertRaises(VideoPathError):
                validate_video_paths([entry], root)

    def test_serialization_is_deterministic_for_input_order(self):
        first = align(
            [
                frame("o1", "original/001.mp4", 20, 2000),
                frame("o0", "original/001.mp4", 10, 1000),
            ],
            [
                frame("m1", "faceswap/001.mp4", 20, 2000),
                frame("m0", "faceswap/001.mp4", 10, 1000),
            ],
        )
        second = tuple(reversed(first))
        self.assertEqual(
            serialize_alignment_records(first),
            serialize_alignment_records(second),
        )
        self.assertTrue(
            serialize_alignment_records(first).endswith("\n")
        )

    def test_missing_pts_decoder_reports_blocked(self):
        with (
            patch("research.align_ff_c23_v1.importlib.util.find_spec", return_value=None),
            patch("research.align_ff_c23_v1.shutil.which", return_value=None),
        ):
            result = preflight_pts_decoder()
        self.assertEqual(result.status, DecoderStatus.BLOCKED)
        self.assertIn("BLOCKED", result.message)


if __name__ == "__main__":
    unittest.main()
