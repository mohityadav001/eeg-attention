# Choosing blink components (24 December 2026, before any decoding)
Current rule (eye channels, r >= 0.5, front peak) missed the blink in sub-001.
Compare on sub-001, 003, 004: A eye channels; B front-minus-eye; C ICLabel "eye blink".
Decision rule, written before results: a method passes if at most 20% of the blink
is left in all three. Among passing methods, take the one removing least other
activity. If none passes, revisit. No decoding score is used.
## Result
A failed (sub-001: 99.9% of the blink left). B and C passed.
Blink left % (001/003/004): B 4.5/3.1/2.5; C 4.0/0.2/13.9.
Other activity removed %: B 7.3/17.5/20.4 (mean 15.1); C 9.3/20.9/8.2 (mean 12.8).
The rule did not say how to combine participants: C is lower on average, B in two of three.
Chosen: B. Known weakness: it still depends on the eye channels.
Full run: review anyone with over 20% blink left, nothing removed, or more than 3 removed.
Any change to the method applies to all participants.

## Fit limit (24 December 2026, before any decoding)
Found: the fixed 500 uV limit left 0-4% of task data for sub-018, 024, 028, 043; 18 of 49 under 70%.
The pilots used 90-96%, so they did not show it.
Change: skip the 1% of 1 s pieces with the largest swing, set per recording. All 49 are refitted.
Accept, written before results: on sub-018, 024, 028 and 043, at most 20% blink left and
at most 3 components removed. Otherwise revisit. No decoding score is used.
