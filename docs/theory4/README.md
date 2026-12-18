1. Fill the yellow `[bracketed]` placeholders (Group ID, two reasons in Task 1, AI-usage contribution) in `Theory_Assignment_4.html`, then remove the yellow `ph` class from each.
2. Put `all_experiments_validation.png` and `gradcam_test_wrong_largest.png` in `figures/` (dashed boxes show until then).
3. Rebuild: `python3 -m venv .venv && .venv/bin/pip install weasyprint python-docx pypdf pymupdf`, then `.venv/bin/python build.py` (writes PDF and DOCX).
4. Without Python tools: open the HTML in Chrome or Edge, Print, A4, margins None, save as PDF.
5. Check the PDF is at most 3 pages before submitting.
6. `.venv/` is git-ignored.
