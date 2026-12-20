# Positive sampling protocol

Fixed after inspecting Small Train and before training B and C. Use the three archived Small Linear seeds, the original one-positive triplet optimization, original seed-specific permutations and original negative row IDs. Select each checkpoint by unrounded Small Validation Recall@1 then MRR@20, retaining the earliest exact tie, including epoch zero. Preserve patience five. Small Test V1 stays closed.

A uses the archived uniform results. B ranks positives by increasing geographic distance. C ranks them by decreasing frozen cosine. For nine candidates use probability (1 + (5 − rank)/8)/9 with average tied ranks. Couple each draw to A by retaining the common probability mass. Record semi-hard transitions of the fixed negatives. Compare exposure across the first five epochs common to every run and report each selected epoch separately.

Only consider D if B or C beats A in mean Recall@1 with strict gains on at least two seeds and no reduction in mean Recall@5, Recall@10 or MRR@20. If both pass, choose by mean Recall@1 then MRR@20. D would mix that alternative with uniform at equal probability. No other sweep or architecture expansion. Report paired seed differences with descriptive 95% Student intervals. This gate allows a follow-up experiment and does not establish significance.
