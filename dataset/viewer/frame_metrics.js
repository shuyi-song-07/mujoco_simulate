/* Display recorded SI values; no frame selection or training-label derivation. */
(function (root) {
  'use strict';
  const finite = x => typeof x === 'number' && Number.isFinite(x);
  function fields(names, kind, arm) {
    return names.map((name, index) => ({name, index})).filter(x => x.name.startsWith(arm + '_')).map(x => {
      const name = x.name.slice(arm.length + 1);
      const width = /width|aperture/.test(name), xyz = /^(target_)?[xyz]$|position_[xyz]/.test(name);
      const linear = width || (kind === 'action' && xyz);
      let label = width ? '爪宽' : name.replace(/^target_/, '').replace(/_rad$/, '');
      label = label.replace(/^joint_?(\d+)$/, '关节 $1').replace('gripper_yaw', '夹爪 Yaw');
      const replacements = {x:'X',y:'Y',z:'Z',roll:'Roll',pitch:'Pitch',yaw:'Yaw'};
      label = replacements[label] || label;
      return {...x, label: label + (linear ? ' (mm)' : ' (°)'), scale:linear ? 1000 : 180 / Math.PI,
        wrapped: kind === 'action' && /roll|pitch|yaw/.test(name)};
    });
  }
  function compare(current, previous, field) {
    const a = previous?.[field.index], b = current?.[field.index];
    let delta = finite(a) && finite(b) ? b - a : null;
    if (delta !== null && field.wrapped) delta = Math.atan2(Math.sin(delta), Math.cos(delta));
    return {previous:finite(a) ? a * field.scale : null, current:finite(b) ? b * field.scale : null,
      delta:delta === null ? null : delta * field.scale};
  }
  function predecessor(rows, map, raw, mode) {
    if (!rows[raw]) return null;
    const index = map.indexOf(raw);
    const previous = mode === 'raw' ? raw - 1 : index > 0 ? map[index - 1] : -1;
    if (previous < 0 || !rows[previous]) return null;
    const a = rows[previous], b = rows[raw];
    if (a.session !== b.session || a.source_episode !== b.source_episode ||
        a.control_epoch == null || b.control_epoch == null || a.control_epoch !== b.control_epoch ||
        (mode === 'cut' && (a.train_sequence_id == null || b.train_sequence_id == null ||
          a.train_sequence_id !== b.train_sequence_id))) return null;
    return previous;
  }
  function gesture(row, arm) {
    const record = row?.gestures?.[arm], category = record?.category;
    if (typeof category !== 'string' || !category || !category.trim())
      return {key:'missing', label:'未记录', tone:'missing', detail:'该帧没有手势类别记录'};
    const names = {Open_Palm:'张掌', Closed_Fist:'握拳', ILoveYou:'ILoveYou',
      Pointing_Up:'食指向上', Thumb_Up:'拇指向上', Thumb_Down:'拇指向下', Victory:'胜利手势', None:'未识别'};
    const label = names[category] || category;
    if (record.reason === 'measurement_unavailable_or_not_causal')
      return {key:'unaligned:'+category, label:'未对齐', tone:'unaligned', detail:`记录：${label}；与本帧未对齐或已过期`};
    const tone = {Open_Palm:'palm', Closed_Fist:'fist', ILoveYou:'ily', None:'unknown'}[category] || 'other';
    return {key:category, label, tone, detail:`记录：${label}`};
  }
  function gestureSegments(rows, arm) {
    const segments = [];
    rows.forEach((row, index) => {
      const current = gesture(row, arm), previous = segments.at(-1);
      if (previous && previous.gesture.key === current.key) previous.end = index + 1;
      else segments.push({start:index, end:index+1, gesture:current});
    });
    return segments;
  }
  const api = {fields, compare, predecessor, gesture, gestureSegments};
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.FrameMetrics = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
