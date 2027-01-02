# Wording for the application

**Status: approved and applied on 2 January 2027.** The separate suggestion at the end has not been applied.

The current wording tells people that an image is authentic. The model cannot know that. It can only say whether an image resembles the fakes it was trained on.

This is a text change only. Scores, thresholds, colours and API values stay the same.

## Image result

| Place | Now | Proposed |
|---|---|---|
| Title, model says real | Appears authentic | **No known AI traces found** |
| Line below it | None | This does not prove the image is real. Images from newer AI tools are often missed. |
| Title, model says fake | Suggests manipulation | **Possible signs of AI or editing** |
| Line below it | None | This is not proof. Real photos are sometimes flagged too. |

## Video result

| Place | Now | Proposed |
|---|---|---|
| `LIKELY_AUTHENTIC` | Likely authentic | **No clear signs of face manipulation** |
| `POTENTIALLY_MANIPULATED` | Potentially manipulated | **Possible face manipulation** |
| `INCONCLUSIVE` | Inconclusive | Inconclusive (no change) |

## Score labels

| Score | Now | Proposed |
|---|---|---|
| 0.00 to 0.20 | Strong authenticity signal | Very low match with known fakes |
| 0.20 to 0.40 | Moderate authenticity signal | Low match with known fakes |
| 0.40 to 0.60 | Near decision boundary | Too close to call |
| 0.60 to 0.80 | Moderate manipulation signal | Some match with known fakes |
| 0.80 to 1.00 | Strong manipulation signal | High match with known fakes |

| Scale | Now | Proposed |
|---|---|---|
| Left | 0.00 Authentic | 0.00 Low match |
| Middle | 0.50 Boundary | 0.50 Threshold |
| Right | 1.00 Manipulated | 1.00 High match |

## PDF report

Use the same titles and labels. Add this sentence to the limitations:

> The model was trained on a small set of older AI generators. A low score does not show that an image is genuine.

## Files changed

- `frontend/src/scorePresentation.js`: score labels
- `frontend/src/components/Results.jsx`: titles, lines below titles, scale labels
- `frontend/src/utils/generateReport.js`: the same text in the PDF
- `frontend/tests/`: expected text in three test files

## Separate suggestion

When the full image and the face crop disagree, the headline still gives a firm answer from the full image alone. Showing "Inconclusive" would be more honest. That changes how the application decides, not only its text, so it needs its own approval.
