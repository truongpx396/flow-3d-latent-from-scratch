# Changelog

What changed for learners, newest first. Each entry says what changed and why.

Format: `- **chNN** (YYYY-MM-DD): what changed. Why it changed.`

## Unreleased

- **Free cloud computers** (2026-12-25): added a guide and one notebook for Google Colab and Kaggle. Learners without a good laptop can run lessons, tests and training for free.
- **Resuming** (2026-12-25): added `--continue` and `--stop-after`. A shutdown signal now saves the exact step, and a damaged checkpoint or log no longer blocks a run. Cloud sessions can end at any moment, and hours of training must survive that.
- **Chapters 00 to 07** (2026-12-25): added as drafts, with tests, quizzes, exercises and worked solutions. Together they lead from a first shape to a complete small 3D latent generator. No outside reader has tested them yet.
- **Appendices A and B** (2026-12-25): added a tensor primer and a math refresher. Beginners can look up the basics without leaving the course.
- **Commands** (2026-12-25): added `flow3d milestone m1` and `m2`, `flow3d data` and `flow3d fetch`. Learners can make each milestone with one command, and clean their own 3D files.
- **Sample shapes** (2026-12-25): added 11 small files in `data/samples/`, some of them broken on purpose. Chapter 03 needs something to repair.
- **Guides** (2026-12-25): added the roadmap, the "how to use this course" page, the targets page and the website setup. Learners can see where to start, and which results to expect.
- **For contributors** (2026-12-25): added a provisional chapter template, `tools/new_chapter.py`, a feedback form, and checks for data, targets, tracks and licenses. New chapters start with the same layout.
- **Commands** (2026-12-25): added `flow3d doctor`, `train`, `sample`, `view` and `speedrun --size smoke`. Learners can run the whole project, from shapes to report, before they read a single lesson.
- **Core** (2026-12-25): added a simple version of all five pipeline stages, run folders that can be resumed, scores and report cards. Every later chapter replaces one of these simple parts.
- **Tools** (2026-12-25): added the chapter builder, the reading checks, the chapter checks and the diagram style. One source file per lesson keeps the notebook, page and script the same.
- **Project** (2026-12-25): added the package setup, folder layout and automatic checks. The lessons need a base that works the same on every computer.
