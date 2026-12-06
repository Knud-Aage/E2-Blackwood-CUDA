package dk.puzzle.blackwood;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * The epoch length can be set with ETERNITY_GPU_EPOCH_LAUNCHES. The runner tests for a boundary with
 * `launchCounter % EPOCH_LAUNCHES == 0`, so a zero must never get through: it would throw an ArithmeticException on the
 * first launch and the supervisor would restart the crashing JVM over and over.
 */
class BlackwoodGpuRunnerEpochLaunchesTest {

    @Test
    void aPositiveValueIsUsedAsGiven() {
        assertEquals(6_000L, BlackwoodGpuRunner.validEpochLaunches(6_000L));
        assertEquals(20_000L, BlackwoodGpuRunner.validEpochLaunches(20_000L));
        assertEquals(1L, BlackwoodGpuRunner.validEpochLaunches(1L));
    }

    @Test
    void zeroAndNegativeValuesFallBackToTheDefaultOfTwentyThousand() {
        assertEquals(20_000L, BlackwoodGpuRunner.validEpochLaunches(0L));
        assertEquals(20_000L, BlackwoodGpuRunner.validEpochLaunches(-1L));
        assertEquals(20_000L, BlackwoodGpuRunner.validEpochLaunches(Long.MIN_VALUE));
    }
}
