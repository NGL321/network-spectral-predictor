"""S1, addendum: the springs from a time-symmetric fit. S1's closed-form ranking asks Granger's question, how one body's
next reading depends on another's, a tick at a time. In the quietest world there is almost nothing new from tick to
tick for a pull to carry, every body's own past predicts it, and that ranking fails. The springs are still in the
data: in a world of undamped linear oscillators x(t + L) + x(t - L) = 2 cos(sqrt(K) L dt) x(t) exactly, and a pair's
block of the stiffnesses K is its spring's pull. S1's procedure with that ranking (`lagged` in `s1_springs`): the top k
pairs at its angles, k chosen by the learner's energy, the kept graph learned as S0 learns.
"""

from common import main
from s1_springs import run

if __name__ == "__main__":
    main("s1l", run)
