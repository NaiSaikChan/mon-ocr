# Contributing

Everyone is welcome: Mon readers, testers and programmers. You can write issues in English, Mon or Burmese.

## Ways to help

- **Report misread images.** Open an issue with the cropped image, the correct text, and what the model read. Please say which font or book it is, if you know.
- **Check the spelling rules.** They are in `monocr/text.py`, with examples in `tests/test_text.py`.
- **Suggest text or fonts** that are free to share. The model learns the letter stacks it sees, so varied text matters.
- **Improve the code.** Good places to start: bold or decorative headings, faded paper, and full-page support.

## Only share what may be shared

Do not post or commit scans, text or fonts unless you made them, they are in the public domain, or their license allows sharing. Name the source and the license. Git ignores your files in `input/` for this reason.

## Changing the code

1. Fork the repository and make a branch.
2. Set it up as described in the [README](README.md#requirements).
3. Make the change. Add a test if it changes text rules, batching or the kernel.
4. Run the tests:

   ```bash
   .venv/bin/python -m unittest
   ```

5. Open a pull request that says what changed and how you checked it. If it affects accuracy, give the CER before and after, on the same images.

Never train on images that you use for testing.

By contributing, you agree that your contribution is licensed under the [Apache License 2.0](LICENSE).
