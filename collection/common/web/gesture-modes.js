/** Map one trusted measurement to the common rate-control wire mode. */
export function gestureMode(hand,p) {
  const threshold={ILoveYou:p.motion_score_min??.75,Closed_Fist:p.close_score_min??.8,Open_Palm:p.open_score_min??.55}[hand.gesture];
  if(!Number.isFinite(hand.gesture_score)||threshold===undefined||hand.gesture_score<threshold)return "HOLD";
  return {ILoveYou:"XY_HOLD",Closed_Fist:"Z_CLOSE",Open_Palm:"Z_OPEN"}[hand.gesture];
}

export function releasesBindingGuard(mode) {
  return mode==="XY_HOLD" || mode==="Z_CLOSE";
}
