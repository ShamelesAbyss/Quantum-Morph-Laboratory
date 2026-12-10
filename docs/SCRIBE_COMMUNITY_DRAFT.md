# Draft response to Rocky07e (not posted)

Thanks for trying the model and for suggesting the arXiv LaTeX dataset. The new SCRIBE workspace lets you ask a compatible local model to edit a selected passage or fix LaTeX, then review the diff before changing your document. The application also has a repeatable 16-task check so that we can compare variants without relying on a few good examples.

The existing Qwen QMF files are compressed general coding models, not LaTeX-only fine-tunes. I don't yet have results showing that a smaller variant preserves the edits or mathematics you care about. The dataset is a useful lead, but individual papers need license and attribution checks before using their text for training. If you have a short example you can share publicly, the original snippet, requested edit and expected result would help distinguish a formatting bug from a mathematical one.
