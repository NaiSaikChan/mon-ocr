# Architecture

[မြန်မာဘာသာ](architecture.my.md)

Mon OCR is one command-line program. It draws Mon text as images, trains Surya OCR 2.5 on them, and reads images with the result. There is no server and no database: the parts pass data to each other as files in folders, so each step can run on its own and run again.

## Overview

```mermaid
flowchart TB
    cli["./mon → __main__.py"]
    subgraph make["1. Make data"]
        prepare["prepare.py<br>render.py<br>render_page.py"]
    end
    subgraph train["2. Train"]
        trainer["bench.py<br>train.py"]
    end
    subgraph use["3. Measure and read"]
        reader["evaluate.py<br>read_page.py"]
    end
    shared["Shared: model.py, data.py, kernel.py, text.py, config.py, config.toml"]
    base["Surya OCR 2.5 + Mon LoRA adapter"]
    cli --> make & train & use
    make -- "work/images" --> train
    train -- "runs/STAGE/best" --> use
    make & train & use --> shared --> base
```

## Code

| File | What it does | Command |
|---|---|---|
| `prepare.py` | Cleans the text, splits it into train, val and test, checks the fonts | `./mon text` |
| `render.py` | Draws lines and paragraphs, then adds dirt and blur | `./mon render line`, `paragraph` |
| `render_page.py` | Draws whole pages, and makes altered copies of real ones | `./mon render page`, `final` |
| `bench.py` | Finds the fastest settings on this machine | `./mon bench` |
| `train.py` | Trains, and continues after a stop | `./mon train` |
| `evaluate.py` | Measures errors, reads crops, merges the adapter into a full model | `./mon eval`, `ocr`, `merge` |
| `read_page.py` | Reads whole pages into `.txt` files | `./mon page` |
| `status.py`, `doctor.py` | Show what is done; check the machine | `./mon status`, `doctor` |
| `text.py` | Mon spelling rules and syllable breaks | shared |
| `data.py` | Image sizes and batches | shared |
| `model.py` | Loads Surya with an adapter, and reads images | shared |
| `kernel.py` | One calculation of Surya, rewritten for Apple's GPU | shared |
| `config.py`, `shaping.py` | Folders and settings; check that stacked letters are drawn correctly | shared |

`mon_ocr.py` is separate on purpose. It reads images with the published model and needs nothing else from this repository.

## Folders

| Folder | Content | In Git |
|---|---|---|
| `input/` | Your text, fonts, images and pages | Only files that may be shared |
| `work/` | Images and reports. They can be made again | No |
| `runs/` | Trained adapters | No |
| `output/` | Text that was read from pages | No |
| `tests/` | Tests of the text rules, the kernel, batching and pages | Yes |

## Training

```mermaid
flowchart LR
    line["1. line<br>drawn lines"] --> paragraph["2. paragraph<br>drawn paragraphs + lines"]
    paragraph --> page["3. page<br>drawn pages + lines + paragraphs"]
    page --> final["4. final<br>copies of real pages + drawn images"]
```

Each stage starts from the `best` adapter of the stage before it. Inside a stage:

1. The model gets an image with its true text, written the way Surya writes it: `<p>text</p>`.
2. Only the small LoRA adapter changes. Surya itself stays as it is.
3. Every few hundred steps the model reads images it has not seen. The adapter with the fewest errors goes to `best/`.
4. The newest state goes to `last/`, so the same command continues after a stop.

## Reading a page

`./mon page page1.png` does this:

1. It loads Surya with the adapter of the newest trained stage. `--with` chooses another one.
2. It enlarges a small image to about 2 million pixels.
3. The model reads the whole page at once and decides the order of the columns itself.
4. The output becomes plain text and goes through the rules in `text.py`.
5. The text is saved in `output/`. If the output reached the length limit, the command prints a warning.

## Design choices

| Choice | Why | Cost |
|---|---|---|
| Train a LoRA adapter, not the whole model | Each version is about 107 MB, and training needs less memory | Reading always needs Surya too, unless the adapter is merged |
| Train mostly on drawn images | The true text is known, and there is no limit to the number | Weaker on old scans that look unlike the drawings |
| Read a page in one pass | Little code, and the model handles columns | The code cannot tell when text was skipped or repeated |
| Four stages | Each can be checked alone, and training goes from easy to hard | They must run in order |
| Fixed library versions | `kernel.py` replaces an internal part of transformers 5.17.0 | Every upgrade needs new checks |

## Decision: one codebase

**Status:** accepted, 2026-12-25

The first version was written on a Mac without Git, and this repository began as a cleaned copy of it. The two then changed separately: whole-page training existed only here, and one spelling fix existed only on the Mac.

| Option | Result |
|---|---|
| Keep two copies and carry changes over by hand | No work now, but changes get lost, as had already happened |
| Make the Mac version the main one | Loses whole-page training and page tests |
| **Make this repository the main one, and the Mac folder a clone of it** | One history. Mac-only changes were moved here first |

What follows from it:

- Every change is a commit here. Pull before you start, and push when you finish.
- Private data stays in the same folder on the Mac, and `.gitignore` keeps it out of Git.
- Messages and comments in the code are in English.
