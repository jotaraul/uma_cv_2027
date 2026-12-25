# Example submission (Part 2)

**Members:** Name Surname, Name Surname

This is an example that follows the format of a submission. Its counter is
deliberately naive, so expect a poor score: use it to see how a submission is
organized, not as a starting point for your method. Your own project also
keeps the `detect` command of Part 1.

## Method

A color threshold, as in the example of Part 1. In one of every ten frames,
the pixels that are saturated and have a warm hue are split into connected
regions, and every region of at least 40 pixels counts as a fruit. The
species of the tree is the most frequent one among all the regions, by their
mean hue. The count is twice the median number of regions per frame, since a
frame shows only one side of the tree. The camera poses are not used.

## Training

None: the thresholds and the factor of two were set by hand.

## Validation scores

Scores on the whole train set, with `evaluate.py`: `count_error` 1.25,
`total_error` 0.55. It gets the species right in only one of the four sequences.

## External resources

None beyond `numpy`, `pillow` and `scipy`.
