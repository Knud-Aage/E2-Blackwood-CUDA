package dk.puzzle.blackwood;

import dk.puzzle.gpu.BlackwoodGpuEngine;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DeepIntakeTest {

    private static final int STRIDE = BlackwoodGpuEngine.DEEP_STRIDE;

    private static int[] identityOrder() {
        int[] order = new int[256];
        for (int i = 0; i < 256; i++) order[i] = i;
        return order;
    }

    /** A board whose cell i holds piece i+1 in rotation i%4; empty from {@code depth} on, as the kernel hands it back. */
    private static int[] board(int depth) {
        int[] b = new int[256];
        for (int i = 0; i < 256; i++) b[i] = i < depth ? (i | ((i % 4) << 24)) : -1;
        return b;
    }

    private static int[] withCellChanged(int[] board, int cell) {
        int[] b = board.clone();
        b[cell] = 200 | (3 << 24); // some other piece and rotation
        return b;
    }

    private static int[] flat(int[][] boards, int... depths) {
        int[] out = new int[boards.length * STRIDE];
        for (int i = 0; i < boards.length; i++) {
            System.arraycopy(boards[i], 0, out, i * STRIDE, 256);
            out[i * STRIDE + 256] = depths[i];
        }
        return out;
    }

    private static DeepIntake intake(int memoryCap, Path scoreFile) {
        return new DeepIntake(identityOrder(), memoryCap, scoreFile);
    }

    private static long[] noArrivals() {
        return new long[BlackwoodGpuEngine.DEEP_STATS_SLOTS];
    }

    @Test
    void boardsThatShareTheirFirst236CellsCountOnce() {
        DeepIntake in = intake(1000, Path.of("no-such-file"));
        int[] a = board(252);
        int[] sibling = withCellChanged(a, 240); // differs only in the last 20 cells
        int[] other = withCellChanged(a, 100);   // differs early
        List<HarvestSelector.Pick> fresh = in.accept(flat(new int[][]{a, sibling, other}, 252, 252, 252), 3, 3, noArrivals(), 1_000_000L);

        assertEquals(2, fresh.size());
        assertEquals(a[0], fresh.get(0).board()[0]);
        assertEquals(other[100], fresh.get(1).board()[100]);
    }

    @Test
    void theBoundaryIsCell236() {
        DeepIntake in = intake(1000, Path.of("no-such-file"));
        int[] a = board(252);
        List<HarvestSelector.Pick> fresh = in.accept(
                flat(new int[][]{a, withCellChanged(a, 235), withCellChanged(a, 236)}, 252, 252, 252), 3, 3, noArrivals(), 0);
        assertEquals(2, fresh.size()); // cell 235 is inside the prefix, cell 236 is not
    }

    @Test
    void aPrefixSeenInAnEarlierLaunchIsNotFreshAgain() {
        DeepIntake in = intake(1000, Path.of("no-such-file"));
        int[] a = board(251);
        assertEquals(1, in.accept(flat(new int[][]{a}, 251), 1, 1, noArrivals(), 0).size());
        assertEquals(0, in.accept(flat(new int[][]{withCellChanged(a, 245)}, 251), 1, 1, noArrivals(), 0).size());
    }

    @Test
    void theMemoryStartsOverWhenItPassesItsCap() {
        DeepIntake in = intake(2, Path.of("no-such-file"));
        int[][] many = {withCellChanged(board(252), 10), withCellChanged(board(252), 11), withCellChanged(board(252), 12)};
        assertEquals(3, in.accept(flat(many, 252, 252, 252), 3, 3, noArrivals(), 0).size());
        assertEquals(3, in.prefixesRemembered());

        // over the cap: cleared before this launch, so the same boards are fresh once more
        assertEquals(3, in.accept(flat(many, 252, 252, 252), 3, 3, noArrivals(), 0).size());
    }

    @Test
    void aBoardWithAnImpossibleDepthIsIgnored() {
        DeepIntake in = intake(1000, Path.of("no-such-file"));
        int[] a = board(252);
        assertEquals(0, in.accept(flat(new int[][]{a}, 999), 1, 1, noArrivals(), 0).size());
    }

    @Test
    void theSummaryCountsArrivalsBoardsAndFreshPrefixesThenStartsOver() {
        DeepIntake in = intake(1000, Path.of("no-such-file"));
        long[] arrivals = noArrivals();
        arrivals[1] = 40; // depth 250
        arrivals[3] = 7;  // depth 252
        int[] a = board(252);
        in.accept(flat(new int[][]{a, withCellChanged(a, 241)}, 252, 252), 2, 9, arrivals, 8_000_000_000L);
        assertNull(in.summaryIfDue(2, 250), "only one launch so far");
        in.accept(new int[0], 0, 0, arrivals, 8_000_000_000L);

        String line = in.summaryIfDue(2, 250);
        assertNotNull(line);
        assertTrue(line.contains("last 2 launches " + String.format("(%.1f G nodes)", 16.0)), line);
        assertTrue(line.contains("250:80"), line);
        assertTrue(line.contains("252:14"), line);
        assertTrue(line.contains("stored 2 at depth >= 250 (7 did not fit)"), line);
        assertTrue(line.contains("new distinct first-236-cell prefixes 1 [252:1/2]"), line);
        assertTrue(line.contains("scoring off"), line);

        // a fresh interval: nothing carried over except the remembered prefixes
        in.accept(new int[0], 0, 0, noArrivals(), 1_000_000_000L);
        in.accept(new int[0], 0, 0, noArrivals(), 1_000_000_000L);
        String next = in.summaryIfDue(2, 250);
        assertTrue(next.contains("last 2 launches " + String.format("(%.1f G nodes)", 2.0)), next);
        assertTrue(next.contains("stored 0"), next);
        assertTrue(next.contains("prefixes 0"), next);
        assertTrue(next.contains("1 prefixes remembered"), next);
    }

    @Test
    void theScoreFileSwitchesScoringOnAndOffWithoutARestart(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("deep_score.txt");
        DeepIntake in = intake(1000, file);
        long t = 1_000_000L;

        assertEquals(0, in.scoreMinDepth(t), "no file: off");
        Files.writeString(file, "252\n");
        assertEquals(0, in.scoreMinDepth(t + 5_000), "the file is only looked at every 30 seconds");
        assertEquals(252, in.scoreMinDepth(t + 31_000));
        Files.delete(file);
        assertEquals(252, in.scoreMinDepth(t + 40_000), "still the cached answer");
        assertEquals(0, in.scoreMinDepth(t + 62_000), "deleted: off again");

        Files.writeString(file, "  250  ");
        assertEquals(250, in.scoreMinDepth(t + 100_000));
        Files.writeString(file, "banana");
        assertEquals(0, in.scoreMinDepth(t + 140_000), "unreadable content means off");
        Files.writeString(file, "300");
        assertEquals(0, in.scoreMinDepth(t + 180_000), "out of range means off");
        Files.writeString(file, "252");
        assertEquals(252, in.scoreMinDepth(t + 220_000));
    }

    @Test
    void theSummaryNamesTheScoringState(@TempDir Path dir) throws IOException {
        Path file = dir.resolve("deep_score.txt");
        Files.writeString(file, "253");
        DeepIntake in = intake(1000, file);
        in.scoreMinDepth(1L);
        in.accept(new int[0], 0, 0, noArrivals(), 1L);
        String line = in.summaryIfDue(1, 250);
        assertTrue(line.contains("scoring ON for depth 253 and deeper"), line);
    }
}
