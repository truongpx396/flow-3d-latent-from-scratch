# Learner feedback form

For people who test a chapter. It takes about 5 minutes. Copy the form, fill it in, and send it to the person who asked you, or open an issue with it.

Please do not write your name or anything private. Choose a short code such as "tester 3", and use the same code for every chapter.

There are no wrong answers. If something is unclear, the chapter is at fault, not you.

```text
Tester code:
Chapter:
Date:
Computer (system, memory, graphics card if any):

BEFORE YOU START
1. How much Python do you know?            [ ] a little  [ ] basic  [ ] a lot
2. Have you trained a neural network?      [ ] never     [ ] a few times  [ ] often
3. Have you worked with 3D before?         [ ] never     [ ] a little     [ ] often

CLARITY
4. The explanations were:   [ ] very clear  [ ] clear  [ ] partly clear  [ ] unclear  [ ] very unclear
5. Which sentence, picture or line of code confused you first?
6. Which word did you have to look up somewhere else?

TIME
7. Reading and exercises took me about ____ hours.
8. The longest wait for the computer was about ____ minutes.
9. Did a step fail, or was a step missing? Copy the message here.

EXERCISES (one line per exercise: tick what is true)
10. Exercise 1:  [ ] done alone  [ ] with a hint  [ ] opened the full solution  [ ] skipped
    Exercise 2:  [ ] done alone  [ ] with a hint  [ ] opened the full solution  [ ] skipped
    Exercise 3:  [ ] done alone  [ ] with a hint  [ ] opened the full solution  [ ] skipped
    Exercise 4:  [ ] done alone  [ ] with a hint  [ ] opened the full solution  [ ] skipped
    Exercise 5:  [ ] done alone  [ ] with a hint  [ ] opened the full solution  [ ] skipped

FINDING A FAULT (only if the chapter or lab had a broken program)
11. Did you find and fix the fault?
    [ ] yes, using only the course   [ ] yes, with other help   [ ] no
12. How did you find it?

IN YOUR OWN WORDS (two or three sentences, without looking at the page)
13. What is the main idea of this chapter?

ONE CHANGE
14. If you could change one thing in this chapter, what would it be?
```

## Extra questions after chapter 07

Ask these when somebody has finished chapters 00 to 07. They should answer without looking at the pages.

1. Why does the generator work on a small code, and not on the shape itself?
2. How does flow matching turn noise into a shape?
3. How many hours did chapters 00 to 07 take in total?

After chapter 13, ask one more: when would you choose a set of vectors, and when sparse voxels?

## For the person who collects the answers

| Goal | Taken from | Reached when |
|---|---|---|
| Study time (SC-002) | question 7, added up | about 25 hours for chapters 00 to 07 |
| Clarity (SC-003) | question 4 | at least 90% answer "clear" or "very clear" |
| Exercises (SC-003) | question 10, core exercises only | at least 80% finish without the full solution |
| Finding faults (SC-004) | question 11 | at least 80% answer "yes, using only the course" |
| Understanding (SC-005) | question 13 and the extra questions | at least 85% are right |

An explanation counts as right when it names the cause, not only the steps. These answers would pass:

- **Small code:** "Most of the grid is boring. The code keeps only what matters, so there is less to learn, and it is faster."
- **Flow matching:** "The model learns the direction from noise to data at each moment. Then it starts from noise, and follows the directions in small steps."
- **Vectors or sparse voxels:** "A set of vectors is small and simple, good for whole forms. Sparse voxels keep fine detail and materials, but need more memory and two steps."

Two people judge the answers separately. If they disagree, they talk about it and write down why.

Put the results in one file per round, such as `dev/feedback/ch00.md`. Write counts, not names: "4 of 5 testers said clear". Every answer to question 5 becomes a change in the lesson, or a note that says why not.
