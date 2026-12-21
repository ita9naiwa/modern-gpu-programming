# Writing an example a reader can debug

An engineer has a correct NumPy expression, a suspicious GPU result and too many threads to inspect. Give them a reason to select one value. Stay with that value until they can tell which line, lane, buffer or instruction could explain the observation.

## A worked editorial example

The fastest way to lose the reader in the shared memory chapter is to begin with `make_swizzle(3, 3, 3)`. Begin with a dot product that should give 44. A missing 30 directs attention to the 6 and the 5. A plain read of the slot where the 6 used to live gets zero after a swizzled write. This gives the reader two different problems to solve. How can the reader and writer agree on the location? Why would we ever move the 6?

1. **Explain the choice.** This matrix load needs 16 bytes per row fragment. An FP16 value occupies two bytes. The low three bits of the element index pick one of eight values that must travel together.
2. **Make the collision visible.** A 64-element row occupies 128 bytes. Each new row starts on the same bank. For this load, draw eight rows and show what happens to their first four bank words. Relate the rows to the lanes supplying addresses and separately identify the lanes receiving the values.
3. **Show how to get out.** Trace one XOR in a small square, undo it, then hold a column fixed and show why two rows cannot collide. Return to the 6 and check the same address in both directions.
4. **Ask what would invalidate it.** Change the element width, the pitch or the instruction, one at a time. Which bits still have the same job? Which parts of the answer came from a choice made by the programmer?

Apply the same test when the chapter has no banks. In multi-GPU RMSNorm, draw the two buffers *before* writing the collective. If they contain partial sums for the same feature, squaring locally erases a cross term. When they contain different completed features, local squares work. The shape of the buffers alone need not distinguish these cases.

## Evidence and limits

- In an introductory programming study, [Margulieux, Morrison and Decker](https://link.springer.com/article/10.1186/s40594-020-00222-7) found an advantage on short-term quizzes with worked examples labeled by subgoal. Average exam performance did not improve significantly. We name the intermediate job, such as keeping the old partial sum alive, and return to it in a different problem.
- [Xie, Nelson and Ko](https://faculty.washington.edu/ajko/papers/Xie2018TracingStrategies.pdf) studied a short, explicit tracing strategy with 24 beginning programmers. We adapt the idea of writing down changing state. A table can follow one accumulator across two K tiles or a shared slot across two uses. Include the value just before it can be overwritten.
- The [PRIMM approach](https://www.raspberrypi.org/blog/primm-talk-in-programming-lessons-research-seminar/) uses prediction and investigation of working programs before modification and construction. Here a runnable CPU calculation supplies a starting result. The reader changes a single input or scheduling decision and checks a specific consequence.
- [Atkinson, Renkl and Merrill](https://doi.org/10.1037/0022-0663.95.4.774) studied self-explanation prompts with progressively less worked-out solutions in probability. A reader here first sees the complete arithmetic, then has to supply a missing lane, predict which test will pass by accident or construct a counterexample.
- The [Institute of Education Sciences practice guide](https://ies.ed.gov/ncee/wwc/PracticeGuide/1) discusses alternating worked examples and problems, connecting concrete and abstract representations, explanation and delayed review. The chapter-end question changes the setting. The workbook mixes related decisions from different chapters for a later visit.

These studies and recommendations informed the editing choices. We have not measured long-term retention for readers of this book. The tests check the calculations and the presentation. A useful reader test is to bring back an unfamiliar shape a few days later and ask the reader to predict the first wrong intermediate value and justify a test for it.

## Checks before adding a new example

- Can the reader state what the caller needs and run or calculate a reference result before seeing the optimization?
- Can they derive each new number, including its unit? Identify a device property, a measured value, an illustrative assumption and a kernel parameter explicitly where they appear.
- Is the small example sufficient to expose the failing implementation? Include a nearby input that would let it pass.
- Can they locate the same value in the real implementation? Spell out any change in shape, packing, precision, mask or order between versions.
- Does the question after the explanation require one new inference? Give a worked answer that survives print, offline reading and disabled scripting.

See [Authoring](AUTHORING.md) for the source format and build checks.
