package dk.puzzle.blackwood;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Function;

/**
 * Picks, out of the population's per-thread record boards, the ones not yet handed to the scorer.
 *
 * <p>A board is not new when its thread has not beaten its own record since the last pass (the
 * kernel replaces a thread's board only for a strictly deeper one, so an unchanged board is the
 * same board), or when another thread already holds an identical board (restoring one checkpoint
 * board into many threads does that).</p>
 */
final class HarvestSelector {

    record Pick(int depth, int[] board) {
    }

    record Selection(List<Pick> picks, int seedReplays, int duplicates) {
    }

    /**
     * The {@code sample} deepest picks, deepest first, plus every other pick at the depth of the last
     * one, so a depth level is never cut in half: equally deep boards are equally promising, and which of
     * them come first is only the luck of the thread order. A {@code sample} of zero or less keeps everything.
     */
    static List<Pick> topWithTies(List<Pick> picks, int sample) {
        List<Pick> sorted = new ArrayList<>(picks);
        sorted.sort(Comparator.comparingInt(Pick::depth).reversed()); // stable: equal depths keep their order
        if (sample <= 0 || sorted.size() <= sample) return sorted;
        int cutoffDepth = sorted.get(sample - 1).depth();
        int end = sample;
        while (end < sorted.size() && sorted.get(end).depth() == cutoffDepth) end++;
        return new ArrayList<>(sorted.subList(0, end));
    }

    private static final int CELLS = 256;

    private final int minDepth;
    private final int memoryCap;
    private final Function<int[], String> fingerprint;
    private final Set<String> seedFingerprints;
    /** SHA-256 of the fingerprint of every board handed out so far. */
    private final Set<String> seen = new HashSet<>();
    private long[] lastHash;

    /**
     * @param fingerprint      a board's cell-wise identity; equal boards must give equal strings
     * @param seedFingerprints the same identity for boards that were handed to the GPU as seeds, which are
     *                         not finds when they come back; read on every pass, so the caller may keep changing it
     */
    HarvestSelector(int minDepth, int memoryCap, Function<int[], String> fingerprint, Set<String> seedFingerprints) {
        this.minDepth = minDepth;
        this.memoryCap = memoryCap;
        this.fingerprint = fingerprint;
        this.seedFingerprints = seedFingerprints;
    }

    Selection select(int[] allBoards, int[] threadDepths) {
        int numThreads = threadDepths.length;
        if (lastHash == null || lastHash.length != numThreads) lastHash = new long[numThreads];
        if (seen.size() > memoryCap) seen.clear();

        List<Pick> picks = new ArrayList<>();
        int seedReplays = 0;
        int duplicates = 0;
        for (int t = 0; t < numThreads; t++) {
            int depth = threadDepths[t];
            if (depth < minDepth) continue;
            long hash = hash(allBoards, t * CELLS);
            if (hash == lastHash[t]) continue;
            lastHash[t] = hash;
            int[] board = Arrays.copyOfRange(allBoards, t * CELLS, (t + 1) * CELLS);
            String fp = fingerprint.apply(board);
            if (seedFingerprints.contains(fp)) {
                seedReplays++;
                continue;
            }
            if (!seen.add(BlackwoodGpuRunner.sha256Hex(fp))) {
                duplicates++;
                continue;
            }
            picks.add(new Pick(depth, board));
        }
        return new Selection(picks, seedReplays, duplicates);
    }

    int seenCount() {
        return seen.size();
    }

    /** A change detector, not an identity: a thread's board differing from its last one is all that is asked of it. */
    private static long hash(int[] boards, int offset) {
        long h = 0x9E3779B97F4A7C15L;
        for (int i = 0; i < CELLS; i++) {
            h = (h ^ boards[offset + i]) * 0xFF51AFD7ED558CCDL;
            h ^= h >>> 32;
        }
        return h == 0 ? 1 : h;
    }
}
