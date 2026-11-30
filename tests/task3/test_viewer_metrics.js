const assert = require('node:assert/strict');
const metrics = require('../../dataset/viewer/frame_metrics.js');
const fields=metrics.fields(['left_x','left_roll','left_gripper_width_m'],'action','left');
assert.equal(metrics.compare([.2,0,.08],[.1,0,.08],fields[0]).delta,100);
assert.equal(metrics.compare([.2,0,.08],null,fields[0]).delta,null);
assert.ok(Math.abs(metrics.compare([0,-Math.PI+.1,0],[0,Math.PI-.1,0],fields[1]).delta-.2*180/Math.PI)<1e-8);
const rows=Array.from({length:6},()=>({session:'one',control_epoch:0,train_sequence_id:0}));
assert.equal(metrics.predecessor(rows,[0,1,5],5,'raw'),4);
assert.equal(metrics.predecessor(rows,[0,1,5],5,'cut'),1);
rows[5].train_sequence_id=1;
assert.equal(metrics.predecessor(rows,[0,1,5],5,'cut'),null);
rows[5].source_episode=1;
assert.equal(metrics.predecessor(rows,[0,1,5],5,'raw'),null);
rows[5].source_episode=undefined;rows[5].control_epoch=null;
assert.equal(metrics.predecessor(rows,[0,1,5],5,'raw'),null);
rows[5].control_epoch=0;rows[5].train_sequence_id=null;
assert.equal(metrics.predecessor(rows,[0,1,5],5,'cut'),null);
assert.equal(metrics.predecessor(rows,[0,1,5],3,'cut'),null);
assert.equal(metrics.predecessor(rows,[0,1,5],6,'raw'),null);
const state=metrics.fields([...Array.from({length:7},(_,i)=>`left_joint${i+1}`),'left_gripper_yaw_rad','left_finger_width'],'state','left');
assert.equal(state.length,9);assert.equal(state[7].label,'夹爪 Yaw (°)');assert.equal(state[8].label,'爪宽 (mm)');
assert.equal(metrics.compare([0,0,0,0,0,0,0,Math.PI,.08],null,state[7]).current,180);
assert.equal(metrics.compare([0,0,0,0,0,0,0,Math.PI,.08],null,state[8]).current,80);
assert.equal(metrics.fields(['left_x','right_x'],'action','right')[0].index,1);
assert.equal(metrics.compare([Infinity],null,fields[0]).current,null);
const gestureRows = [
 {keep:true, gestures:{left:{category:'Open_Palm'},right:{category:'Closed_Fist'}}},
 {keep:false, gestures:{left:{category:'Open_Palm'},right:{category:'ILoveYou'}}},
 {keep:true, gestures:{left:{category:'Open_Palm',reason:'measurement_unavailable_or_not_causal'}}},
 {keep:true, gestures:{left:{category:'None'}}},
 {keep:true, original_control_labels:{interaction_modes:{left:'Z_CLOSE'}}},
];
assert.equal(metrics.gesture(gestureRows[0],'left').label,'张掌');
assert.equal(metrics.gesture(gestureRows[0],'right').label,'握拳');
assert.equal(metrics.gesture(gestureRows[1],'right').label,'ILoveYou');
assert.equal(metrics.gesture(gestureRows[2],'left').label,'未对齐');
assert.match(metrics.gesture(gestureRows[2],'left').detail,/张掌/);
assert.equal(metrics.gesture(gestureRows[3],'left').label,'未识别');
assert.equal(metrics.gesture(gestureRows[4],'left').label,'未记录');
assert.equal(metrics.gesture(gestureRows[0],'missing').label,'未记录');
const segments=metrics.gestureSegments(gestureRows,'left');
assert.deepEqual(segments.map(s=>[s.start,s.end,s.gesture.label]),[
 [0,2,'张掌'],[2,3,'未对齐'],[3,4,'未识别'],[4,5,'未记录']
]);
assert.deepEqual(metrics.gestureSegments([],'left'),[]);
console.log('Viewer frame metrics and gestures passed');
