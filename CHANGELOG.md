# Changelog

What changed for learners, newest first. Each entry says what changed and why.

Format: `- **chNN** (YYYY-MM-DD): what changed. Why it changed.`

## Unreleased

- **Continued runs** (2026-12-31): a run that stopped while a 3D convolution was learning could differ in the last digit after `--continue` on Windows. Now it matches an unbroken run exactly there, too. GitHub's Windows machines found it.
- **Chapter 23, exercise 5** (2026-12-31): the check now takes about half a minute instead of more than a minute. It still shows a clear difference.
