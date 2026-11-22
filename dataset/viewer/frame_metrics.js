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
  const api = {fields, compare, predecessor};
  if (typeof module === 'object' && module.exports) module.exports = api;
  root.FrameMetrics = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
