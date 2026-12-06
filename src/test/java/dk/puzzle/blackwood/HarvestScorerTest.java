package dk.puzzle.blackwood;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HarvestScorerTest {

    private static int[] boardTaggedWith(int tag) {
        int[] b = new int[256];
        b[0] = tag;
        return b;
    }

    /** A scorer that blocks on the first board until released, so a test can queue the rest behind it. */
    private static final class GatedScorer implements HarvestScorer.Scorer {
        final CountDownLatch firstStarted = new CountDownLatch(1);
        final CountDownLatch release = new CountDownLatch(1);
        final List<Integer> depths = Collections.synchronizedList(new ArrayList<>());
        final List<Integer> tags = Collections.synchronizedList(new ArrayList<>());

        @Override
        public void score(int depth, int[] board) throws Exception {
            if (depths.isEmpty()) {
                depths.add(depth);
                tags.add(board[0]);
                firstStarted.countDown();
                release.await();
                return;
            }
            depths.add(depth);
            tags.add(board[0]);
        }
    }

    @Test
    void scoresTheDeepestWaitingBoardFirstAndOlderBeforeNewerAtEqualDepth() throws Exception {
        GatedScorer scorer = new GatedScorer();
        HarvestScorer hs = new HarvestScorer(scorer, 100, "test-scorer-order");
        hs.start();
        hs.submit(249, boardTaggedWith(0)); // taken immediately, then held by the gate
        assertTrue(scorer.firstStarted.await(5, TimeUnit.SECONDS));

        hs.submit(250, boardTaggedWith(1));
        hs.submit(252, boardTaggedWith(2));
        hs.submit(250, boardTaggedWith(3));
        hs.submit(251, boardTaggedWith(4));
        scorer.release.countDown();

        assertTrue(hs.awaitIdle(5_000));
        assertEquals(List.of(249, 252, 251, 250, 250), scorer.depths);
        assertEquals(List.of(0, 2, 4, 1, 3), scorer.tags);
        assertEquals(5, hs.scored());
        hs.stop();
    }

    @Test
    void dropsTheShallowestBoardsWhenOverCapacity() throws Exception {
        GatedScorer scorer = new GatedScorer();
        HarvestScorer hs = new HarvestScorer(scorer, 3, "test-scorer-capacity");
        hs.start();
        hs.submit(240, boardTaggedWith(0));
        assertTrue(scorer.firstStarted.await(5, TimeUnit.SECONDS));

        assertEquals(0, hs.submit(250, boardTaggedWith(1)));
        assertEquals(0, hs.submit(251, boardTaggedWith(2)));
        assertEquals(0, hs.submit(252, boardTaggedWith(3)));
        assertEquals(1, hs.submit(253, boardTaggedWith(4))); // 250 goes
        assertEquals(1, hs.submit(248, boardTaggedWith(5))); // the newcomer is the shallowest, so it goes itself
        assertEquals(3, hs.pending());
        assertArrayEquals(new int[]{253, 251}, hs.pendingDepthRange());
        assertEquals(2, hs.dropped());
        scorer.release.countDown();

        assertTrue(hs.awaitIdle(5_000));
        assertEquals(List.of(240, 253, 252, 251), scorer.depths);
        hs.stop();
    }

    @Test
    void aFailingBoardDoesNotStopTheBoardsBehindIt() throws Exception {
        List<Integer> seen = Collections.synchronizedList(new ArrayList<>());
        HarvestScorer.Scorer scorer = (depth, board) -> {
            seen.add(depth);
            if (depth == 251) throw new IllegalStateException("scoring blew up");
        };
        HarvestScorer hs = new HarvestScorer(scorer, 100, "test-scorer-failure");
        // Queue before starting so the order is fixed regardless of scheduling.
        hs.submit(251, boardTaggedWith(1));
        hs.submit(250, boardTaggedWith(2));
        hs.submit(249, boardTaggedWith(3));
        hs.start();

        assertTrue(hs.awaitIdle(5_000));
        assertEquals(List.of(251, 250, 249), seen);
        assertEquals(2, hs.scored());
        assertEquals(1, hs.failed());
        hs.stop();
    }

    @Test
    void anErrorFromTheScorerIsSurvivedToo() throws Exception {
        List<Integer> seen = Collections.synchronizedList(new ArrayList<>());
        HarvestScorer.Scorer scorer = (depth, board) -> {
            seen.add(depth);
            if (depth == 252) throw new StackOverflowError();
        };
        HarvestScorer hs = new HarvestScorer(scorer, 100, "test-scorer-error");
        hs.submit(252, boardTaggedWith(1));
        hs.submit(251, boardTaggedWith(2));
        hs.start();

        assertTrue(hs.awaitIdle(5_000));
        assertEquals(List.of(252, 251), seen);
        assertEquals(1, hs.failed());
        hs.stop();
    }

    @Test
    void picksUpBoardsSubmittedAfterItWentIdle() throws Exception {
        List<Integer> seen = Collections.synchronizedList(new ArrayList<>());
        HarvestScorer hs = new HarvestScorer((depth, board) -> seen.add(depth), 100, "test-scorer-idle");
        hs.start();
        assertTrue(hs.awaitIdle(5_000));
        assertNull(hs.pendingDepthRange());

        hs.submit(250, boardTaggedWith(1));
        assertTrue(hs.awaitIdle(5_000));
        hs.submit(251, boardTaggedWith(2));
        assertTrue(hs.awaitIdle(5_000));
        assertEquals(List.of(250, 251), seen);
        hs.stop();
    }

    @Test
    void awaitIdleTimesOutWhileBusyAndTheWorkerIsANamedDaemon() throws Exception {
        GatedScorer scorer = new GatedScorer();
        AtomicReference<Thread> workerThread = new AtomicReference<>();
        HarvestScorer hs = new HarvestScorer((depth, board) -> {
            workerThread.set(Thread.currentThread());
            scorer.score(depth, board);
        }, 100, "test-scorer-thread");
        hs.start();
        hs.submit(250, boardTaggedWith(1));
        assertTrue(scorer.firstStarted.await(5, TimeUnit.SECONDS));

        assertFalse(hs.awaitIdle(100), "still scoring, so not idle");
        Thread w = workerThread.get();
        assertTrue(w.isDaemon(), "must never keep the JVM alive");
        assertEquals("test-scorer-thread", w.getName());

        scorer.release.countDown();
        assertTrue(hs.awaitIdle(5_000));
        hs.stop();
    }
}
