# Whole pages

| Folder | What it is for |
|---|---|
| `train/` | Real pages used in the last training stage (`./mon render final`) |
| `test/` | Your own test pages for `./mon eval pages`. Training never reads this folder, and Git ignores it |

Each page is an image and a text file with the same name, such as `page001.png` and `page001.txt`. In the text, columns follow each other in reading order, and a blank line separates paragraphs.

## The five pages in `train/`

These are the real pages that version 3 of the published model was trained on, with the exact text used.

| Page | Content |
|---|---|
| `page001`, `page003`, `page009` | Mon book pages, one column |
| `page004` | Page from a Mon grammar, in Mon, English and Burmese |
| `page006` | Mon newspaper page, two columns, with some English |

They are single pages from printed publications, included so that others can repeat and study the training. The rights stay with their authors and publishers, and the Apache License of this repository does not cover them. If you hold the rights to a page and want it removed, please open an issue.
