package dk.puzzle.blackwood;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HarvestSelectorTest {

    private static final int THREADS = 6;

    /** The board a thread holds is identified by {@code tag} alone; the rest of its 256 cells is fixed filler. */
    private static void setBoard(int[] all, int thread, int tag) {
        for (int i = 0; i < 256; i++) all[thread * 256 + i] = 7 * i + 1;
        all[thread * 256] = tag;
    }

    private static String identity(int[] board) {
        return Arrays.toString(board);
    }

    private static HarvestSelector selector(Set<String> seeds) {
        return new HarvestSelector(248, 200_000, HarvestSelectorTest::identity, seeds);
    }

    private static int[] population() {
        int[] all = new int[THREADS * 256];
        for (int t = 0; t < THREADS; t++) setBoard(all, t, 1000 + t);
        return all;
    }

    @Test
    void picksEveryBoardAtOrAboveTheMinimumDepthAndNothingShallower() {
        HarvestSelector sel = selector(new HashSet<>());
        int[] depths = {252, 248, 247, 250, 100, 255};
        HarvestSelector.Selection s = sel.select(population(), depths);

        assertEquals(4, s.picks().size());
        List<Integer> picked = s.picks().stream().map(HarvestSelector.Pick::depth).toList();
        assertEquals(List.of(252, 248, 250, 255), picked);
        assertEquals(0, s.seedReplays());
        assertEquals(0, s.duplicates());
    }

    @Test
    void picksCarryTheThreadsOwnBoardAsACopy() {
        HarvestSelector sel = selector(new HashSet<>());
        int[] all = population();
        HarvestSelector.Selection s = sel.select(all, new int[]{250, 250, 250, 250, 250, 250});

        assertEquals(THREADS, s.picks().size());
        for (int t = 0; t < THREADS; t++) {
            assertArrayEquals(Arrays.copyOfRange(all, t * 256, (t + 1) * 256), s.picks().get(t).board());
        }
        int[] before = s.picks().get(2).board().clone();
        all[2 * 256 + 5] = -12345; // the harvest reads a scratch buffer that is reused next time
        assertArrayEquals(before, s.picks().get(2).board());
    }

    @Test
    void aThreadThatHasNotBeatenItsRecordIsNotPickedAgain() {
        HarvestSelector sel = selector(new HashSet<>());
        int[] all = population();
        int[] depths = {250, 250, 250, 250, 250, 250};
        assertEquals(THREADS, sel.select(all, depths).picks().size());

        HarvestSelector.Selection again = sel.select(all, depths);
        assertEquals(0, again.picks().size());
        assertEquals(0, again.duplicates());

        // thread 3 improves its record; only it comes back
        setBoard(all, 3, 5003);
        depths[3] = 251;
        HarvestSelector.Selection third = sel.select(all, depths);
        assertEquals(1, third.picks().size());
        assertEquals(251, third.picks().get(0).depth());
        assertEquals(5003, third.picks().get(0).board()[0]);
    }

    @Test
    void aBoardHeldByTwoThreadsIsPickedOnce() {
        HarvestSelector sel = selector(new HashSet<>());
        int[] all = population();
        setBoard(all, 4, 1001); // same board as thread 1
        HarvestSelector.Selection s = sel.select(all, new int[]{250, 250, 250, 250, 250, 250});

        assertEquals(THREADS - 1, s.picks().size());
        assertEquals(1, s.duplicates());
    }

    @Test
    void aBoardSeenEarlierIsNotPickedWhenAnotherThreadReachesItLater() {
        HarvestSelector sel = selector(new HashSet<>());
        int[] all = population();
        int[] depths = {250, 250, 250, 250, 250, 250};
        sel.select(all, depths);

        setBoard(all, 0, 1005); // thread 0 now holds what thread 5 already showed
        HarvestSelector.Selection s = sel.select(all, depths);
        assertEquals(0, s.picks().size());
        assertEquals(1, s.duplicates());
    }

    @Test
    void seedReplaysAreSkippedAndCounted() {
        int[] all = population();
        Set<String> seeds = new HashSet<>();
        seeds.add(identity(Arrays.copyOfRange(all, 2 * 256, 3 * 256)));
        HarvestSelector sel = selector(seeds);

        HarvestSelector.Selection s = sel.select(all, new int[]{250, 250, 250, 250, 250, 250});
        assertEquals(THREADS - 1, s.picks().size());
        assertEquals(1, s.seedReplays());
        assertTrue(s.picks().stream().noneMatch(p -> p.board()[0] == 1002));
    }

    @Test
    void twoDifferentBoardsAtTheSameDepthAreBothPicked() {
        HarvestSelector sel = selector(new HashSet<>());
        HarvestSelector.Selection s = sel.select(population(), new int[]{251, 251, 100, 100, 100, 100});
        assertEquals(2, s.picks().size());
        assertEquals(1000, s.picks().get(0).board()[0]);
        assertEquals(1001, s.picks().get(1).board()[0]);
    }

    @Test
    void keepsWorkingAfterItsMemoryIsCleared() {
        HarvestSelector sel = new HarvestSelector(248, 3, HarvestSelectorTest::identity, new HashSet<>());
        int[] all = population();
        int[] depths = {250, 250, 250, 250, 250, 250};
        assertEquals(THREADS, sel.select(all, depths).picks().size());
        assertTrue(sel.seenCount() > 3);

        // the memory is over its cap, so it is cleared on the next pass; unchanged threads still are not picked again
        assertEquals(0, sel.select(all, depths).picks().size());
        assertEquals(0, sel.seenCount());

        setBoard(all, 1, 9001);
        depths[1] = 252;
        HarvestSelector.Selection s = sel.select(all, depths);
        assertEquals(1, s.picks().size());
        assertEquals(9001, s.picks().get(0).board()[0]);
    }

    @Test
    void aChangedThreadCountStartsFromScratch() {
        HarvestSelector sel = selector(new HashSet<>());
        int[] small = new int[2 * 256];
        setBoard(small, 0, 1);
        setBoard(small, 1, 2);
        assertEquals(2, sel.select(small, new int[]{250, 250}).picks().size());

        HarvestSelector.Selection s = sel.select(population(), new int[]{250, 250, 250, 250, 250, 250});
        assertEquals(THREADS, s.picks().size());
    }

    private static List<HarvestSelector.Pick> picksAt(int... depths) {
        List<HarvestSelector.Pick> out = new ArrayList<>();
        for (int i = 0; i < depths.length; i++) out.add(new HarvestSelector.Pick(depths[i], new int[]{i}));
        return out;
    }

    private static List<Integer> depthsOf(List<HarvestSelector.Pick> picks) {
        return picks.stream().map(HarvestSelector.Pick::depth).toList();
    }

    @Test
    void keepsEverythingWhenThereAreNoMoreBoardsThanTheSample() {
        List<HarvestSelector.Pick> out = HarvestSelector.topWithTies(picksAt(249, 251, 250), 20);
        assertEquals(List.of(251, 250, 249), depthsOf(out));
        assertTrue(HarvestSelector.topWithTies(List.of(), 20).isEmpty());
    }

    @Test
    void takesExactlyTheSampleWhenNoBoardIsTiedAtTheCutoff() {
        List<HarvestSelector.Pick> out = HarvestSelector.topWithTies(picksAt(250, 254, 249, 252, 251, 253), 4);
        assertEquals(List.of(254, 253, 252, 251), depthsOf(out));
    }

    @Test
    void includesEveryBoardTiedWithTheLastOneOfTheSample() {
        // the 3rd deepest board is at 251, and four more boards sit at 251 too
        List<HarvestSelector.Pick> out = HarvestSelector.topWithTies(picksAt(251, 250, 252, 251, 249, 251, 251, 251), 3);
        assertEquals(List.of(252, 251, 251, 251, 251, 251), depthsOf(out));
    }

    @Test
    void aDepthLevelLargerThanTheSampleIsTakenInFull() {
        int[] depths = new int[300];
        Arrays.fill(depths, 251);
        List<HarvestSelector.Pick> out = HarvestSelector.topWithTies(picksAt(depths), 20);
        assertEquals(300, out.size());
    }

    @Test
    void boardsBelowTheCutoffDepthAreLeftOut() {
        List<HarvestSelector.Pick> out = HarvestSelector.topWithTies(picksAt(253, 252, 252, 251, 250, 250, 249), 3);
        assertEquals(List.of(253, 252, 252), depthsOf(out));
    }

    @Test
    void equalDepthsKeepTheirOriginalOrder() {
        List<HarvestSelector.Pick> out = HarvestSelector.topWithTies(picksAt(250, 251, 250, 251, 250), 1);
        assertEquals(List.of(251, 251), depthsOf(out));
        assertEquals(1, out.get(0).board()[0]);
        assertEquals(3, out.get(1).board()[0]);
    }

    @Test
    void aSampleOfZeroMeansNoLimit() {
        List<HarvestSelector.Pick> out = HarvestSelector.topWithTies(picksAt(248, 254, 250, 249, 252), 0);
        assertEquals(List.of(254, 252, 250, 249, 248), depthsOf(out));
    }
}
