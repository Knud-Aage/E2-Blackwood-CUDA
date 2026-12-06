package dk.puzzle.blackwood;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;

import java.util.Comparator;
import java.util.TreeSet;

/**
 * Scores harvested GPU boards on a background thread, so the launch loop never waits for
 * HoleSolver. Boards are taken deepest first; if more arrive than the capacity allows, the
 * shallowest are dropped.
 *
 * <p>Scoring is pure CPU work of about a second per board while a harvest can hand over thousands,
 * which is why it must not run on the thread that feeds the GPU.</p>
 */
final class HarvestScorer {

    private static final Logger logger = LogManager.getLogger(HarvestScorer.class);

    /** Scores one board, returning whatever the caller wants to count; only its failure matters here. */
    interface Scorer {
        void score(int depth, int[] board) throws Exception;
    }

    private record Candidate(int depth, long sequence, int[] board) {
    }

    private final Scorer scorer;
    private final int capacity;
    private final Thread worker;
    /** Best (deepest, then oldest) first; guarded by {@code this}. */
    private final TreeSet<Candidate> queue = new TreeSet<>(
            Comparator.comparingInt(Candidate::depth).reversed().thenComparingLong(Candidate::sequence));
    private long nextSequence;
    private boolean busy;
    private boolean stopped;
    private long scored;
    private long failed;
    private long dropped;

    HarvestScorer(Scorer scorer, int capacity, String threadName) {
        this.scorer = scorer;
        this.capacity = capacity;
        this.worker = new Thread(this::run, threadName);
        this.worker.setDaemon(true);
        // Normal priority on purpose. At the lowest priority this thread was starved on the
        // development machine while the C# solver kept it busy: boards that take about a second
        // took minutes. A daemon that never keeps the JVM alive is all the isolation it needs.
    }

    void start() {
        worker.start();
    }

    /** Stops the worker after the board it is scoring now; whatever is still queued is discarded. */
    synchronized void stop() {
        stopped = true;
        notifyAll();
    }

    /** @return how many queued boards were dropped to stay within capacity (the shallowest ones) */
    synchronized int submit(int depth, int[] board) {
        queue.add(new Candidate(depth, nextSequence++, board));
        int overflow = 0;
        while (queue.size() > capacity) {
            queue.pollLast();
            overflow++;
        }
        dropped += overflow;
        notifyAll();
        return overflow;
    }

    synchronized int pending() {
        return queue.size();
    }

    synchronized long scored() {
        return scored;
    }

    synchronized long failed() {
        return failed;
    }

    synchronized long dropped() {
        return dropped;
    }

    /** Depth of the deepest and shallowest waiting board, or {@code null} when nothing is waiting. */
    synchronized int[] pendingDepthRange() {
        return queue.isEmpty() ? null : new int[]{queue.first().depth(), queue.last().depth()};
    }

    /** Waits until the queue is empty and nothing is being scored. */
    synchronized boolean awaitIdle(long timeoutMillis) throws InterruptedException {
        long deadline = System.nanoTime() + timeoutMillis * 1_000_000L;
        while (!queue.isEmpty() || busy) {
            long left = (deadline - System.nanoTime()) / 1_000_000L;
            if (left <= 0) return false;
            wait(left);
        }
        return true;
    }

    private void run() {
        while (true) {
            Candidate next;
            synchronized (this) {
                while (queue.isEmpty() && !stopped) {
                    busy = false;
                    notifyAll();
                    try {
                        wait();
                    } catch (InterruptedException e) {
                        return;
                    }
                }
                if (stopped) {
                    busy = false;
                    notifyAll();
                    return;
                }
                next = queue.pollFirst();
                busy = true;
            }
            try {
                scorer.score(next.depth(), next.board());
                synchronized (this) {
                    scored++;
                }
            } catch (Throwable t) {
                synchronized (this) {
                    failed++;
                }
                logger.warn("Scoring a harvested {}-piece board failed; carrying on with the next one", next.depth(), t);
            }
        }
    }
}
