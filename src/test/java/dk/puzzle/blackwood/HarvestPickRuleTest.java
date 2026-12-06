package dk.puzzle.blackwood;

import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HarvestPickRuleTest {

    private static final int SAMPLE = 20;
    private static final int FLOOR = 251;

    private static List<HarvestSelector.Pick> boards(int... countAtDepth) {
        // countAtDepth = pairs of (depth, count); boards get distinct contents so they can be told apart
        List<HarvestSelector.Pick> out = new ArrayList<>();
        for (int i = 0; i < countAtDepth.length; i += 2) {
            for (int k = 0; k < countAtDepth[i + 1]; k++) {
                int[] board = new int[256];
                board[0] = out.size();
                out.add(new HarvestSelector.Pick(countAtDepth[i], board));
            }
        }
        return out;
    }

    private static long atDepth(List<HarvestSelector.Pick> picks, int depth) {
        return picks.stream().filter(p -> p.depth() == depth).count();
    }

    @Test
    void theDeepestSampleIsKeptEvenWhenAllOfThemAreShallow() {
        List<HarvestSelector.Pick> chosen = BlackwoodGpuRunner.pickForScoring(boards(250, 138), SAMPLE, FLOOR);
        assertEquals(SAMPLE, chosen.size());
    }

    @Test
    void extraBoardsBelowTheFloorAreLeftOut() {
        // 30 at 251 fill the sample and then 10 more at 251 are extras that count; the 40 at 250 do not
        List<HarvestSelector.Pick> chosen = BlackwoodGpuRunner.pickForScoring(boards(251, 30, 250, 40), SAMPLE, FLOOR);
        assertEquals(30, chosen.size());
        assertEquals(30, atDepth(chosen, 251));
    }

    @Test
    void everyBoardAtTheFloorOrDeeperIsKeptEvenWhenTheSampleEndsAboveIt() {
        // the 20 deepest are all at 253, but the boards at 252 and 251 are still worth scoring; the 250s are not
        List<HarvestSelector.Pick> chosen = BlackwoodGpuRunner.pickForScoring(boards(253, 25, 252, 10, 251, 4, 250, 40), SAMPLE, FLOOR);
        assertEquals(25 + 10 + 4, chosen.size());
        assertEquals(0, atDepth(chosen, 250));
    }

    @Test
    void whenTheSampleReachesBelowTheFloorTheShallowBoardsInItStay() {
        // 3 at 252 and 5 at 251 are above the floor; the sample tops itself up with 12 of the 250s and stops there
        List<HarvestSelector.Pick> chosen = BlackwoodGpuRunner.pickForScoring(boards(252, 3, 251, 5, 250, 90), SAMPLE, FLOOR);
        assertEquals(SAMPLE, chosen.size());
        assertEquals(3, atDepth(chosen, 252));
        assertEquals(5, atDepth(chosen, 251));
        assertEquals(12, atDepth(chosen, 250));
    }

    @Test
    void aBoardJustBelowTheSampleAtTheFloorDepthIsKept() {
        List<HarvestSelector.Pick> chosen = BlackwoodGpuRunner.pickForScoring(boards(251, 21), SAMPLE, FLOOR);
        assertEquals(21, chosen.size());
    }

    @Test
    void aBoardJustBelowTheSampleBelowTheFloorIsLeftOut() {
        List<HarvestSelector.Pick> chosen = BlackwoodGpuRunner.pickForScoring(boards(251, 20, 250, 1), SAMPLE, FLOOR);
        assertEquals(20, chosen.size());
        assertEquals(0, atDepth(chosen, 250));
    }

    @Test
    void fewerBoardsThanTheSampleAreAllKept() {
        assertEquals(5, BlackwoodGpuRunner.pickForScoring(boards(249, 5), SAMPLE, FLOOR).size());
        assertTrue(BlackwoodGpuRunner.pickForScoring(List.of(), SAMPLE, FLOOR).isEmpty());
    }

    @Test
    void theResultIsDeepestFirst() {
        List<HarvestSelector.Pick> input = boards(250, 10, 253, 2, 251, 30, 252, 3);
        List<HarvestSelector.Pick> chosen = BlackwoodGpuRunner.pickForScoring(input, SAMPLE, FLOOR);
        for (int i = 1; i < chosen.size(); i++) {
            assertTrue(chosen.get(i - 1).depth() >= chosen.get(i).depth(), "not deepest first at " + i);
        }
        assertEquals(253, chosen.get(0).depth());
    }

    @Test
    void aSampleOfZeroKeepsEverythingDeepestFirst() {
        List<HarvestSelector.Pick> chosen = BlackwoodGpuRunner.pickForScoring(boards(248, 7, 250, 100, 252, 2), 0, FLOOR);
        assertEquals(109, chosen.size());
        assertEquals(252, chosen.get(0).depth());
        assertEquals(248, chosen.get(chosen.size() - 1).depth());
    }

    @Test
    void aFloorAtOrBelowTheScoringDepthScoresEverything() {
        assertEquals(138 + 7, BlackwoodGpuRunner.pickForScoring(boards(250, 138, 248, 7), SAMPLE, 248).size());
        assertEquals(138 + 7, BlackwoodGpuRunner.pickForScoring(boards(250, 138, 248, 7), SAMPLE, 0).size());
    }

    @Test
    void theInputListIsNotChanged() {
        List<HarvestSelector.Pick> input = boards(250, 30, 253, 2);
        int firstDepth = input.get(0).depth();
        BlackwoodGpuRunner.pickForScoring(input, SAMPLE, FLOOR);
        assertEquals(32, input.size());
        assertEquals(firstDepth, input.get(0).depth());
    }

    @Test
    void sameDepthBoardsKeepTheirOrderSoTheChoiceIsRepeatable() {
        List<HarvestSelector.Pick> input = boards(250, 30);
        List<HarvestSelector.Pick> chosen = BlackwoodGpuRunner.pickForScoring(input, SAMPLE, FLOOR);
        for (int i = 0; i < SAMPLE; i++) assertEquals(input.get(i).board()[0], chosen.get(i).board()[0]);
    }
}
