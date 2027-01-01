# Changelog

What changed for learners, newest first. Each entry says what changed and why.

Format: `- **chNN** (YYYY-MM-DD): what changed. Why it changed.`

## Unreleased

- **Continued runs** (2026-12-31): a run that stopped while a 3D convolution was learning could differ in the last digit after `--continue` on Windows. Now it matches an unbroken run exactly there, too. GitHub's Windows machines found it.
- **Chapter 23, exercise 5** (2026-12-31): the check now takes about half a minute instead of more than a minute. It still shows a clear difference.
- **Reference pages** (2026-12-31): the habits, the glossary and the table of times now link to every chapter. Troubleshooting has two new tables: messages of later chapters, and problems without a message. Until now, it helped mostly with chapters 00 to 08.
- **Resources** (2026-12-31): all links and licenses were checked again. The page now also lists the papers, books and tools that single lessons use.
- **Targets** (2026-12-31): the page now shows how long each small run takes on a laptop and on the free machines of GitHub.
- **Contribution guide** (2026-12-31): added [CONTRIBUTING.md](CONTRIBUTING.md). It shows how to correct a lesson, add a chapter or a bonus topic, and change what the course promises. Learners often see best what is unclear.
- **Links** (2026-12-31): every change now checks links to files and headings. A monthly report checks all web pages, licenses and dates, and keeps one issue up to date.
- **Resources** (2026-12-31): the table of tools now states the license of every tool, so that nobody builds on one that forbids commercial use.
- **Chapter 23** (2026-12-31): added as a draft, with tests, a quiz, exercises and worked solutions. It joins all parts, plans a day of training by hand, and shows that a stopped run gives the same model as an unbroken one. Now the course has an end that proves everything before it.
- **`flow3d speedrun`** (2026-12-31): now follows one sparse recipe at three sizes. It checks the data, shows the time of every stage, and refuses to start when the time or the money is not enough. `--add materials,splats` and `--from-scratch-encoder` are new. Nobody has run the two large sizes yet.
- **`flow3d submit`** (2026-12-31): checks a report card and prepares an entry for the new [leaderboard](LEADERBOARD.md). It sends nothing.
- **First steps** (2026-12-31): the front page and `flow3d doctor` now send beginners to `flow3d milestone m1`. The speedrun has grown to about 10 minutes, and a first success should come sooner.
- **Report card** (2026-12-31): the hours now also count preparing and scoring, not only training. With `--usd-per-hour`, the report shows the cost. A version of the code with changed files is now marked with `-changed`.
- **Fine shapes** (2026-12-31): reports and estimates no longer unpack all training shapes at once. With 256 cells per side, this would have needed hundreds of gigabytes. We found it in a rehearsal, before anybody paid for a graphics card.
- **Chapters 20 and 21** (2026-12-27): added as drafts, with tests, quizzes, exercises and worked solutions. They plan larger models before anybody pays for them, share the work among several workers, and teach a finished model new shapes. Until now, the course ended with small models that learners had built alone.
- **`flow3d plan`** (2026-12-27): suggests for a card, a budget and a number of objects whether to use, fine-tune or build a model, and how large it can be.
- **`--workers N`** (2026-12-27): trains one model with several programs. Two workers give the same model as one. We have tested this only on processors so far.
- **`flow3d train finetune`** (2026-12-27): teaches a finished run new shapes with small extra matrices. With `--base triposg`, it starts from a large open model, in our own code. `flow3d eval --compare base` shows before and after.
- **Decision guides** (2026-12-27): added "build, fine-tune or use a finished model".
- **Frontier watch** (2026-12-27): added a page about new research directions. It sorts each one by the part of the pipeline that it changes, so that learners can place the next paper alone.
- **Chapters 18, 19 and 22** (2026-12-26): added as drafts, with tests, quizzes, exercises and worked solutions. They judge a model fairly, teach it to need fewer steps, and put it on a page that turns a photo into a 3D file. Until now, learners could train a model, but not say how good it is.
- **`flow3d eval`** (2026-12-26): writes a full report, or compares two runs. For each score, it says whether the difference is real or luck. Small tests show large differences by chance, and learners should not believe them.
- **`flow3d train distill`** (2026-12-26): makes a fast copy of a finished run. In our small test, the copy made shapes 8.5 times as fast, and no quality score changed for certain.
- **`flow3d demo`** (2026-12-26): opens a page on your own computer. It names the objects that the model knows, warns about other photos, and marks each file as generated. No photo is saved.
- **`flow3d train`** (2026-12-26): the settings check now accepts `train.stage = "material_generator"`, which is the real name of that stage. Before, it accepted only a name that did not work.
- **Debugging lab 6** (2026-12-26): added a training that goes on after a break, with a low loss and bad shapes. Long runs on rented computers are often interrupted, so learners should know this mistake.
- **Report card** (2026-12-26): added four optional scores for variety, photos, loose parts and generator speed. Older reports stay valid.
- **Chapters 16 and 17** (2026-12-26): added as drafts, with tests, quizzes, exercises and worked solutions. They turn a generated shape into a clean mesh with materials, or into Gaussian splats. Until now, a result was a heavy, plain mesh.
- **`flow3d export`** (2026-12-26): writes `.glb` files with materials, and `.ply` files with splats. It also reports how far the surface moved, so that nobody loses detail without noticing.
- **`flow3d view`** (2026-12-26): now shows splat files, too. The viewer is our own and works without the internet.
- **Decision guides** (2026-12-26): added "mesh or splats", with our own measurements.
- **Debugging lab 5** (2026-12-26): added a file that is closed, and that still shows holes in every viewer.
- **Failure gallery** (2026-12-26): added four pictures: a mesh with too few triangles, texture seams, needles in splats, and a wrong size in another program.
- **ch03** (2026-12-26): the tool that closes holes made a mistake when the rim of a hole touched itself. It works now. Chapter 16 needs it for generated shapes.
- **Chapters 12 to 15** (2026-12-26): added as drafts, with tests, quizzes, exercises and worked solutions. They work only where the surface is, build a rough shape first and its detail second, and paint it with color, roughness and metalness. The full-size runs have not happened yet.
- **Staged generators** (2026-12-26): one command now trains several models in order. `structure.from_run` takes a finished rough stage from another run. `flow3d sample` also draws the rough shape. So learners can see which stage made a mistake.
- **Decision guides** (2026-12-26): added a page that helps to choose a way to store shapes, and to choose between vector sets and sparse voxels. It uses our own measurements, also where the newer method loses.
- **Debugging lab 4** (2026-12-26): added a model whose blocks are right but do not fit together. This mistake hides well, because the training loss stays low.
- **Failure gallery** (2026-12-26): added four pictures: missing thin parts, a surface like stairs, lumps in empty space, and light that is baked into the color.
- **Real furniture** (2026-12-26): added a tool that gives a data pack fine distances and materials. We tried the materials with three real objects. The complete pack is not built yet.
- **Chapters 08 to 11** (2026-12-25): added as drafts, with tests, quizzes, exercises and worked solutions. They make training about three times faster, store shapes as sets of vectors, and turn a photo into a shape. The full-size runs have not happened yet.
- **Milestone M3** (2026-12-25): added `flow3d milestone m3` and `flow3d sample --image`. A learner can send their own photo to a model that they trained.
- **Speed-ups** (2026-12-25): the settings under `[speed]` now work, and `flow3d bench` measures each of them on your computer. `train.accumulate` learns from large batches with little memory. `autoencoder.from_run` reuses a trained autoencoder, so nobody trains it twice.
- **Debugging lab 3** (2026-12-25): added a photo model that works with many photos and fails with one. Tests with batches hide this fault, so learners should meet it once.
- **Failure gallery** (2026-12-25): added four pictures of photo problems: an ignored photo, too much guidance, a background that becomes a shape, and a flat hidden side.
- **Responsible use** (2026-12-25): added a page about artists' rights, removal requests and labels for generated shapes. Learners now work with other people's objects.
- **Hardware and cost** (2026-12-25): added a page with measured times, goals for the full runs, and a list for memory problems. Nobody should rent a machine without these numbers.
- **Real furniture** (2026-12-25): added the tools that choose and prepare 6,507 openly licensed objects, and cards that describe them. The data pack itself is not built or published yet.
- **ch03** (2026-12-25): a data pack now also hands over surface points, sharp points and photos. Chapters 09 and 11 need them.
- **Four-photo test** (2026-12-25): added a page that asks people which photo a generated shape was made from, and a command that counts the answers. Automatic scores judge shapes badly, so people decide the main quality claim.
- **Capstone budget** (2026-12-25): added the trial code, and measured how many tokens real furniture needs. It is about 3,000 per object, not 2,000. The one-day budget must be proven before chapters 12 to 15 depend on it.
- **Debugging labs** (2026-12-25): added three broken models with guiding questions, hints and an automatic check. Learners can practice finding a fault before they meet one in their own work.
- **Failure gallery** (2026-12-25): added eight pictures of common failures, each with a cause, a check and a fix. The chapters link to them from "Pitfalls". Learners can compare their screen with a picture.
- **Help pages** (2026-12-25): added [troubleshooting](docs/troubleshooting.md) and [ten good habits](docs/patterns.md), and five missing words in the glossary. Learners can solve most problems alone.
- **Quizzes** (2026-12-25): the answer now links to the section to read again, and every quiz and exercise is checked automatically.
- **ch04, ch07** (2026-12-25): corrected two pitfalls. Measurements showed other symptoms than the text had promised.
- **Out of memory** (2026-12-25): the message no longer recommends two settings that have no effect before chapter 08.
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
