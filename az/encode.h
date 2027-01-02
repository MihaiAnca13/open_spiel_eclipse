// Feature layout of the network input. This file is the only place offsets live.
// Every value is clamped to [-4, 4]; "rel" seats are 0 = viewer, then seat order.
#ifndef ECLIPSE_AZ_ENCODE_H_
#define ECLIPSE_AZ_ENCODE_H_

#include "az/encoding.h"

namespace eclipse_az {

constexpr int kMaxTokens = 250;
// Headroom for factions / parts added to the engine later.
constexpr int kSpeciesW = 16, kShipTypeW = 8, kPartIdW = 64, kTechIdW = 48, kMinorW = 16;
constexpr int kPlanetW = 8, kTracks = 3, kColors = 5;
constexpr int kRelW = kPlayers + 2;  // rel seat, NPC, none

enum StatsF {  // a ship's or a part's stats
  kStInit, kStComputer, kStShield, kStHull, kStDrive, kStEnergy,
  kStCannon, kStMissile = kStCannon + kColors, kStatsW = kStMissile + kColors
};
enum PartF { kPtPresent = kStatsW, kPtDiscovery, kPtJump, kPtMorph, kPartW };
enum TileF {  // a sector tile
  kTlPlanets, kTlPoints = kTlPlanets + kPlanetW, kTlArtifact, kTlEdges,
  kTlAncients = kTlEdges + 6, kTlGuardian, kTlGcds, kTlPortal, kTlDiscovery,
  kTlType,
  kTlPulsar = kTlType + 8,
  kTlBlackHole,                               // [Ring I kind, border kind]
  kTlSupernova = kTlBlackHole + 2, kTlExploded, kTlNebula, kTileW
};

enum GlobalF {
  kGPlayers,                                  // [2 to 6 in this game]
  kGRound = kGPlayers + 5, kGRoundHot, kGPhase = kGRoundHot + 10, kGActor = kGPhase + 4,
  kGNpcAiType = kGActor + kRelW,              // [GCDS, Guardian, Ancient][3 types]
  // Variant rules
  kGHyperlanes = kGNpcAiType + 9, kGRiftCannonRule, kGCommunityParts, kGCommunityRepMod,
  kGGalacticEvents, kGPassTurnOrder,
  kGPendingRoll,                              // chance node: [black hole, supernova]
  kGBlackHoleShip = kGPendingRoll + 2,        // [type] of the ship in the Black Hole
  kGBlackHoleBorder = kGBlackHoleShip + 4,
  kGTilesLeft,                                // [ring] tiles an Explore can still draw
  kGInnerBag = kGTilesLeft + 3,
  kGInnerDiscard = kGInnerBag + 16, kGMiddleBag = kGInnerDiscard + 16,
  // Middle and outer: only "not seen yet" is public, in SECTOR_TABLE order.
  kGMiddleDiscard = kGMiddleBag + 32, kGOuterUnseen = kGMiddleDiscard + 32,
  kGOuterDiscard = kGOuterUnseen + 32, kGOuterStack = kGOuterDiscard + 32,
  kGTechBag, kGDiscoveryBag, kGRepBag, kGTechUnseen,
  kGMinorPool = kGTechUnseen + 40, kGPassed = kGMinorPool + kMinorW,
  kGRevealedCounts, kGRevealed = kGRevealedCounts + 31,
  kGDeclined = kGRevealed + 31,               // [proposer rel][partner rel]
  kGMinorPending = kGDeclined + kPlayers * kPlayers,           // rel one-hot
  // Explore
  kGShrinePlaced = kGMinorPending + kRelW,    // Lyra already placed one this Research
  kGExPhase, kGExPlayer = kGExPhase + 10,
  kGExLeft = kGExPlayer + kRelW, kGExDrawn0, kGExDrawn1 = kGExDrawn0 + kTileW,
  kGExSelected = kGExDrawn1 + kTileW, kGExPart = kGExSelected + kTileW,
  // Research, build, upgrade, influence, move: activations left (> 0 = in flight)
  kGActivations = kGExPart + kPartW, kGActiveOwner = kGActivations + 5,
  kGMoveSteps = kGActiveOwner + kRelW, kGMoveWarp, kGReturnPlanets,
  kGReturnOrbitals = kGReturnPlanets + kPlanetW,
  // Diplomacy
  kGDipPhase, kGDipProposer = kGDipPhase + 6, kGDipPartner = kGDipProposer + kRelW,
  kGDipSides = kGDipPartner + kRelW,
  kGUpkeepStep = kGDipSides + 3, kGUpkeepPlayer = kGUpkeepStep + 5,
  // Combat
  kGCbPhase = kGUpkeepPlayer + kRelW, kGCbRound = kGCbPhase + 11, kGCbAttacker,
  kGCbDefender = kGCbAttacker + kRelW, kGCbPending = kGCbDefender + kRelW,
  kGCbShipType = kGCbPending + kRelW,
  kGCbDice = kGCbShipType + kShipTypeW,       // [colour][value 0 = unrolled .. 6]
  kGCbDieColor = kGCbDice + kColors * 7, kGCbDieValue = kGCbDieColor + kColors,
  kGCbDieIndex = kGCbDieValue + 7, kGCbDieCount, kGCbSplitLeft, kGCbMissiles, kGCbPopAttack,
  kGCbPopDamage, kGCbRepPlayer, kGCbRepTarget = kGCbRepPlayer + kRelW,
  kGCbRepDrawn,                               // [value], only for the drawer
  kGCbRepEarned = kGCbRepDrawn + 4, kGCbBattles, kGCbBattleIdx, kGCbShipOrder,
  kGCbInfluencePlayer = kGCbShipOrder + 4, kGCbDiscoveryPlayer = kGCbInfluencePlayer + kRelW,
  kGlobalW = kGCbDiscoveryPlayer + kRelW
};

enum PlayerF {
  kPSpecies, kPActivations = kPSpecies + kSpeciesW, kPTradeRate = kPActivations + 6,
  kPDiscPenalty, kPColonyTotal, kPColonyReady, kPRepSlots,
  kPViewer = kPRepSlots + 3, kPActor, kPPassed, kPEliminated, kPPassWouldStart,
  kPTurnPos, kPPassPos = kPTurnPos + kPlayers,
  kPDiscsSectors = kPPassPos + kPlayers, kPDiscsActions, kPDiscsReactions, kPDiscsFree, kPDiscsExtra,
  kPMoney, kPScience, kPMaterials, kPStored, kPIncome, kPUpkeep, kPNet, kPUpkeepNext,
  kPNetNext, kPProd, kPProdNext = kPProd + 3, kPCubes = kPProdNext + 3,
  kPGraveyard = kPCubes + 3, kPTechCount = kPGraveyard + 3,
  kPTechs = kPTechCount + 3, kPVp = kPTechs + 40,  // 9 sources then total
  kPRepTiles = kPVp + 10, kPRepValues,        // [value], viewer only
  kPAmbassadorFrom = kPRepValues + 4, kPAmbassadorsHeld = kPAmbassadorFrom + kPlayers,
  kPAmbassadorsPending, kPTraitor, kPDiscoveryVpTiles, kPArtifactChunks, kPWarpEligible,
  kPOrbitals, kPMonoliths, kPUnits, kPBuildCost = kPUnits + 4,
  kPInventory = kPBuildCost + 6, kPMinor = kPInventory + kPartIdW,
  // Can the viewer form diplomatic relations with this player, else why not.
  kPDiplomacy = kPMinor + kMinorW, kPBonusTiles = kPDiplomacy + 9,  // reputation, artifact
  kPPendingWild = kPBonusTiles + 2, kPPartsUsed, kPMagellanDiscUsed,
  kPShrines,                                  // Lyra: space is empty
  kPPendingDiscoveries = kPShrines + 9, kPOrbitalPending,
  kPLimbo,                                    // swallowed ships: [kind 2][rounds left 0-2][type 4]
  kPWormGenAdds = kPLimbo + 24,               // hexes the Wormhole Generator would open
  kPlayerW
};
enum DiplomacyReason {
  kDipPossible, kDipSelfOrOut, kDipTraitor, kDipNoSlot, kDipNoCube, kDipHasAmbassador,
  kDipNoWormhole, kDipShipsMet, kDipDeclined
};

enum HexF {
  kHPlaced, kHQ, kHR, kHDistance, kHTile,
  kHOwner = kHTile + kTileW, kHOccupied = kHOwner + kRelW,
  kHFree = kHOccupied + kPlanetW, kHDiscovery = kHFree + kPlanetW, kHOrbital, kHMonolith,
  kHWarpVp, kHPinned, kHExplore = kHPinned + kPlayers, kHReachable = kHExplore + kPlayers,
  kHTravel = kHReachable + kPlayers, kHBattleOrder = kHTravel + kPlayers, kHBattle, kHActiveBattle,
  kHExploreZone, kHRetreatOption, kHPopAttack, kHInfluenceChoice, kHDiscoveryChoice,
  kHUncontrolled, kHOrbitalFull, kHShrines, kHHome = kHShrines + 4,  // shrines: money, science, materials, gray
  kHRollPending = kHHome + kPlayers,                 // home of rel seat; then supernova / black hole roll
  kHExplodeOdds,                              // Supernova, this Round's Cleanup
  kHPulsarLast, kHPulsarUser = kHPulsarLast + 3,  // last action [build, move, upgrade], by rel seat
  kHPulsarUsed = kHPulsarUser + kPlayers,            // [rel seat] already used it this Round
  kHNebulaPart = kHPulsarUsed + kPlayers,            // [a, b, c]; all three share a's q, r
  kHExploreGen = kHNebulaPart + 3,            // [rel seat] could explore with the Generator
  kHTilesLeft = kHExploreGen + kPlayers,             // empty hex: tiles its ring can still give
  kHRepDraw,                                  // Reputation draws for wiping the others here
  kHPopulate,                                 // planets the viewer can populate now
  kHFrontier,                                 // has a Wormhole facing unexplored space
  kHexW};

enum ShipsF {
  kSOwner, kSType = kSOwner + kRelW, kSCount = kSType + kShipTypeW, kSDamage, kSHpLeft,
  kSInitiative, kSDrive, kSCanLeave, kSActive, kSSteps, kSWarping, kSRetreating,
  kSArrival, kSDefender, kSTimeline, kSFiring, kSAwaitRoll,
  // Move activations from here for a ship that can get there (flag), else 0, 0.
  kSCentre, kSCentreReach, kSRival, kSRivalReach,  // Galactic Center, a rival's Sector
  kShipsW
};

enum BlueprintF {
  kBOwner, kBType = kBOwner + kRelW, kBStats = kBType + kShipTypeW,
  kBParts = kBStats + kStatsW,                // count per part id
  kBCapacity = kBParts + kPartIdW, kBEmpty, kBHitNoShield, kBHitViewer = kBHitNoShield + 1,
  kBOnBoard, kBCost, kBJump, kBMorph, kBMuon, kBCommunity, kBlueprintW
};

enum TechF {
  kTId, kTTrack = kTId + kTechIdW, kTBaseCost = kTTrack + 4, kTMinCost, kTCopies,
  kTPart,                                     // PartF of the unlocked ship part
  kTUnlocks = kTPart + kPartW,                // starbase orbital monolith adv-money adv-science
                                              // adv-materials warp wormhole-generator
  kTOffered = kTUnlocks + 8, kTUnseen,
  kTPrice,                                    // [rel seat], best track with room
  kTBuyable = kTPrice + kPlayers, kTOwned = kTBuyable + kPlayers, kTechW = kTOwned + kPlayers
};

enum MoveKind {
  kMvPass, kMvResearchStart, kMvResearchStop, kMvResearch, kMvBuildStart, kMvBuild, kMvBuildStop,
  kMvExploreStart, kMvExploreZone, kMvExplorePlace, kMvExploreDiscard, kMvExploreRotate,
  kMvClaimYes, kMvClaimNo, kMvDiscoveryReward, kMvDiscoveryVp, kMvSelectTile, kMvDrawAgain,
  kMvSkipSecond, kMvExploreStop, kMvTrade, kMvColony, kMvInfluenceStart, kMvInfluenceStop,
  kMvInfluenceTo, kMvReclaim, kMvReturnTrack, kMvUpgradeStart, kMvUpgrade, kMvUpgradeStop,
  kMvMoveStart, kMvMoveStep, kMvWarpEnter, kMvWarpTo, kMvMoveStop, kMvUpkeepColonyDone,
  kMvUpkeepPayDone, kMvCombatContinue, kMvAttack, kMvRetreat, kMvDieTarget, kMvRepSelect,
  kMvRepSkip, kMvPopTarget, kMvCombatInfluenceYes, kMvCombatInfluenceNo, kMvShipOrder,
  kMvPropose, kMvDiploTrack, kMvDiploReturn, kMvDiploSwap, kMvDiploAccept, kMvDiploDecline,
  kMvMinor, kMvMinorTrack, kMvArtifactTrack, kMvReactUpgrade, kMvReactBuild, kMvReactMove,
  kMvWild, kMvColonyResource, kMvReroll, kMvKeepDie, kMvShrine,
  kMvPulsarBuild, kMvPulsarMove, kMvPulsarUpgrade, kMvBlackHoleReturn,
  kMoveKindCount
};

enum MoveF {
  kMCost, kMGain = kMCost + 3,                // money, science, materials
  kMVp = kMGain + 3, kMTrack, kMPlanet = kMTrack + 4, kMBuild = kMPlanet + kPlanetW,
  kMAmount = kMBuild + 6, kMCountAfter, kMUpkeepDelta, kMFlag,
  kMRivalLink,                                // the placed Sector wormholes to a rival's
  kMDetail,                                   // meaning depends on the kind:
  kMRemoved = kMDetail, kMPlaced = kMRemoved + kPartW, kMResult = kMPlaced + kPartW,  // upgrade
  kMTile = kMDetail,                                                  // select/place/discard
  kMRotation = kMDetail, kMEdges = kMRotation + 6, kMLinks = kMEdges + 6,  // rotate
  kMDieColor = kMDetail, kMDieValue = kMDieColor + kColors, kMDieDamage, kMDieKills,  // die
  kMRepValue = kMDetail, kMSlotFrom = kMRepValue + 4, kMSlotTo = kMSlotFrom + 3, kMToValue = kMSlotTo + 3,  // diplomacy
  kMMinor = kMDetail,
  kMoveW = kMResult + kStatsW
};
static_assert(kTileW <= kMoveW - kMDetail && kMinorW <= kMoveW - kMDetail);

}  // namespace eclipse_az
#endif  // ECLIPSE_AZ_ENCODE_H_
