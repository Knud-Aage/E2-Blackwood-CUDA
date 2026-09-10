package dk.puzzle.tools;

import dk.puzzle.core.PieceLoader;
import dk.puzzle.model.PieceInventory;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Regression cover for {@link HoleSolver#checkFiveClueCompliance}, so the live pipeline can report
 * ground-truth five-clue compliance on every evaluated board rather than only the ones a person
 * happens to spot-check.
 */
class HoleSolverFiveClueComplianceTest {

    private static final String COMPLIANT_462_LINK =
            "https://e2.bucas.name/#puzzle=Eternity2&board_w=16&board_h=16&board_edges="
                    + "acdaafhcaelfacqeadpcaepdadteacidadgcadgdabmdaencaboeacsbaeibaabedsdahvjslrwvqpqrpskppgmstmrgiwpmgiiwgqiimokqnjroovmjsjwgijjlbabjdidajnviwlmnqiklkkgimttkrkgtpllkomnljvomklqjrqwlmulwwswujprsbaepdweavvlwmtrvksntgvgsrnkvgwqngiwtnkpgolnkorglwilillkiwvwlrtkveaetesealgosrjkgnnvjgrinkmnrqgqmwvjgpnsvnpgngtnpllogktnlwvwtkvwveabveqbaooiqkvkovijvisoinnnsqgtnjiggstjigigtnqwiosnqnplstwhpwvgwbacvbgbaijpjkqtjjskqoqwsntmqtlqtgvvljqovwoiqwmsoniomlprihiqpgpnicaepbpcapjppttpjkkntwhqkmorhqtjovvitoknvigmksqugoqnqrtrqqvgtntqveabtcocappropvwpntovqqwtrluqjmllijjmnmpjmiomujsinthjrgrtgkogqhmkbachcrbarmorwksmounkwovuuisolirijuripmmuonpmspwnhkrprwpkollwmtplcadtbjfaosujskssnhskvrkhsmtrrmhmrwmmmqhwphjqwkuhrvmkpsuvlrlspnqrdaenfvcausuvsphsstopkuvttmsuhgimmtlghjltjrijujtrminjuksilwokquiweaeucrfausgrhwusokuwvulksrtuiqorlhuqlghhisjgthusnlvhsnhlouqniowueafofqfagmpqujvmuhsjlsuhtgwsolugulplhwqljhhwunhhvhunhruhqvprwkrvfackfubaplouvmqlsommurhowhtrukjhprhkqunrhmwuhjumuoujuvgophtvrphhcacpbdaaofadqeafmfaehbaftfabjbafhcabnfacwdafufadufafgfaftdafhdadcaad";

    private static final int CELL_181 = 210;

    private static PieceInventory inventory;
    private static int[] compliantBoard;

    @BeforeAll
    static void loadBoard() {
        inventory = new PieceInventory(PieceLoader.loadPieces());
        compliantBoard = HoleSolver.decodeBoardAuto(COMPLIANT_462_LINK, inventory, false);
    }

    @Test
    void externallyVerifiedBoardReportsFiveOfFive() {
        assertEquals(18, HoleSolver.findConflicts(compliantBoard).size(), "fixture should score 462/480");
        HoleSolver.FiveClueCompliance result = HoleSolver.checkFiveClueCompliance(compliantBoard, inventory);
        assertTrue(result.isFullyCompliant(), "failed=" + result.failedPieces());
        assertEquals(5, result.matchedCount());
        assertTrue(result.failedPieces().isEmpty());
    }

    /**
     * Rotating a single clue piece in place must be detected and named. This is exactly the defect
     * class that went unnoticed for days: piece present, cell correct, rotation wrong.
     */
    @Test
    void aClueAtTheWrongRotationIsDetectedAndNamed() {
        int[] board = Arrays.copyOf(compliantBoard, 256);
        board[CELL_181] = dk.puzzle.util.PieceUtils.rotate(board[CELL_181]);

        HoleSolver.FiveClueCompliance result = HoleSolver.checkFiveClueCompliance(board, inventory);

        assertFalse(result.isFullyCompliant(), "a 90-degree-rotated clue must not count as compliant");
        assertEquals(4, result.matchedCount());
        assertEquals(1, result.failedPieces().size());
        assertEquals(181, result.failedPieces().get(0));
    }

    /** All four non-centre rotations were wrong at once before the fix -- make sure that shape is caught too. */
    @Test
    void allFourNonCentreCluesRotatedIsReportedAsOneOfFive() {
        int[] board = Arrays.copyOf(compliantBoard, 256);
        for (int cell : new int[]{34, 45, 210, 221}) {
            board[cell] = dk.puzzle.util.PieceUtils.rotate(board[cell]);
        }

        HoleSolver.FiveClueCompliance result = HoleSolver.checkFiveClueCompliance(board, inventory);

        assertEquals(1, result.matchedCount(), "only the centre should still match");
        assertEquals(4, result.failedPieces().size());
    }
}
