# Why some lag after a sudden, unmarked slowdown cannot be removed (causal lower bound)

Setup. A live follower outputs p(t) = F(x[0, t - L]), a function of the audio heard up to t minus its fixed
detection delay L (benchmark clock 0.12 s plus the onset network's look-ahead). The truth is the beat of the
last note actually played, b(t).

Two performances. A and B are identical up to time T. At T, A plays the next score note (beat b_k).
B holds the previous note (beat b_{k-1}) and plays b_k only at T + D (a sudden slowdown, not marked in the score).

Claim. For every causal follower F and every t in [T, T + L):  |p_A(t) - b_A(t)| + |p_B(t) - b_B(t)| >= b_k - b_{k-1}.

Proof. For t < T + L, the audio F can use, x[0, t - L], ends before T, where A and B are still identical.
So p_A(t) = p_B(t) = p. But b_A(t) = b_k and b_B(t) = b_{k-1}. By the triangle inequality,
|p - b_k| + |p - b_{k-1}| >= |b_k - b_{k-1}|. QED.

Consequence. Over A and B together, any follower pays at least one full note step during a window of length L,
whatever its model (Kalman, HMM, neural). This holds for any value of D, including D = 0.
The only ways to shrink the window are: (1) a smaller L (a faster onset detector), or (2) prior knowledge that
makes one of A or B impossible (a fermata or ritardando written in the score). (2) helps only where the score marks it.
v5 already chooses p to minimise the expected error at onset instants (it reports early by lead = 0.105 s).
What CAN still improve: reaction AFTER T + L (how fast the follower trusts the new evidence), and L itself.
