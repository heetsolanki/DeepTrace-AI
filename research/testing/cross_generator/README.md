# Cross-generator evaluation intake

Run from the repository root with the existing virtual environment. The default command scores the 12 historical manual diagnostics in place and calculates the known-source comparison from archived development predictions. The JSON includes separate cohorts, class denominators, both views' confusion matrices, fake-score quantiles and per-file diagnostic scores.

```powershell
.\venv\Scripts\python.exe -m research.testing.evaluate_cross_generator
```

## Adding reviewed examples

The local intake has this layout. For a new checkout, create the folders you need and copy [manifest_template.csv](manifest_template.csv) to the indicated location. The repository ignores files under `data/`.

```text
data/cross_generator/
  manifest.csv
  diagnostic/     new or manually inspected evaluation examples
  train/          separate material for a possible future experiment
  validation/     separate model-selection examples
  final_test/     sealed, metadata only
```

1. Put an original JPEG, PNG or WebP in its assigned directory. Record its relative path, e.g. `diagnostic/portrait.png`. Record `authentic,real`, `generated,fake` or `edited,fake` in the **kind** and **label** columns respectively. Use `ChatGPT` or `Gemini` as the source for owner-confirmed exports, and a collection or camera source for photos. Enter a provenance reference such as a local export receipt or a dated owner confirmation tied to this file. Prompt and notes can be empty. Defer unverified files until their source is known.
2. Assign a content category and a shared group to photos and their edits, repeated subjects or shoots, prompt families, variants, and re-exports. Review similar images before assigning groups. Keep a whole group in one split. Reserve every previously inspected example and its relatives for diagnostics. Original manual files and the confirmed original/edit pair are already registered in [manual_manifest.csv](manual_manifest.csv).
3. Obtain the fingerprints for an eligible local input and paste the two values into the manifest. For a sealed entry, use fingerprints supplied by its custodian. The evaluator compares sealed metadata without opening the file.

```powershell
.\venv\Scripts\python.exe -m research.testing.evaluate_cross_generator --fingerprint diagnostic/portrait.png
.\venv\Scripts\python.exe -m research.testing.evaluate_cross_generator --intake
```

The evaluator checks files against their SHA-256 and perceptual hashes, rejects exact duplicates, and checks the joint intake and manual manifests for groups, matching normalized prompts and perceptual-hash candidates that cross splits. New intake files also undergo an exact-hash check against Dataset v4 development metadata. Human grouping covers semantic relationships and transformations that a 64-bit perceptual hash can miss. Keep one cumulative intake manifest across runs.

Only the manual, diagnostic and validation pools receive scores, each separately. A missing file or fingerprint mismatch in an unsealed row stops the run. Empty partitions have explicit counts. The generated-versus-authentic figures exclude edits. Scores for edits appear under their source and kind, and a missing face has no crop score. Score summaries use the minimum, first quartile, median, third quartile and maximum. Confusion matrices use actual rows and predicted columns in fake, real order.
