/* ACT closed-loop deployment for the LightManip page (apple -> plate, left arm).
   Usage:
     1. Train, then in the training folder:  python serve_policy.py --ckpt outputs/best.pt
     2. Open the LightManip page (the screw-version package page works; it is the
        same scene the data was collected in), open the browser console, paste
        this whole file, then run:   ACTDeploy.start()
     3. ACTDeploy.stop() to halt. Each start() randomizes apple/plate inside the
        same distribution the demonstrations were collected from.

   How it works: at 10 Hz it renders the same three cameras used in collection
   (256x192, wrist cameras at the pulled-back pose from inject.js — NOT the
   page preview pose), sends images + 14-dim state to the policy server, and
   applies the returned absolute joint target: q1..q4 -> EEF point via the
   analytic FK below (verified against all 19,366 frames of dataset v2:
   max EEF error 0.003 scene units), fed into armL.cur so the page's own
   spring dynamics, IK and finger geometry do the rest. Joint targets are
   clamped to the demonstration range (widened) and rate-limited per step.
   Grasp attach/release mirrors the expert: when the gripper closes to the
   apple's contact opening with the tip centred on it, the apple becomes
   arm.carry (rigid between the pads); opening past contact+0.12 releases it (expert only opens to ~0.52). */
(function () {
  var SCALE = 5.15, BASE_Y = 0.075, OFF = 0.2249, A = 0.264, B = 0.25131;
  /* demonstration q ranges (v2), widened a little */
  var QMIN = [-3.85, 0.70, -2.75, 0.55], QMAX = [-2.25, 2.10, -0.85, 1.55];
  var MAX_DQ = 0.30;           /* rad per 0.1 s step, rate limit */
  var timer = null, renderer = null, ep = null;
  var statusCb = null, infoCb = null;
  function setStatus(s, detail){ if(statusCb) try{ statusCb(s, detail||''); }catch(e){} }

  function fk(arm, q) {
    var D = Math.PI + q[1] - OFF - q[2];
    var C = D + OFF - q[3];
    var wx = -0.02 + A * Math.cos(q[1]) + B * Math.cos(D);
    var wz = 0.1005 + A * Math.sin(q[1]) + B * Math.sin(D);
    var u = wx + 0.2392 * Math.cos(C), zz = wz + 0.2392 * Math.sin(C);
    var radial = u * SCALE, bp = armBasePos(arm);
    return new THREE.Vector3(bp.x - radial * Math.sin(q[0]),
                             zz * SCALE + BASE_Y,
                             bp.z - radial * Math.cos(q[0]));
  }
  function wristPose(arm, cam) {   /* identical to collection (inject.js) */
    var frame = arm.jointRots[5];
    frame.updateWorldMatrix(true, false);
    cam.position.copy(frame.localToWorld(new THREE.Vector3(-0.14, arm.camSign * 0.22, 0.10)));
    cam.lookAt(frame.localToWorld(new THREE.Vector3(0.30, 0, -0.02)));
  }
  function renderCams() {
    if (!renderer) {
      renderer = new THREE.WebGLRenderer({ canvas: document.createElement('canvas'), antialias: false });
      renderer.setPixelRatio(1); renderer.setSize(256, 192, false);
      if ('outputColorSpace' in renderer && THREE.SRGBColorSpace) renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping; renderer.toneMappingExposure = 1.12;
      [camTopObj, camLObj, camRObj].forEach(function (c) { c.aspect = 256 / 192; c.updateProjectionMatrix(); });
    }
    var pose = headCamPose();
    camTopObj.position.copy(pose.pos); camTopObj.lookAt(pose.look);
    wristPose(armL, camLObj); wristPose(armR, camRObj);
    var ringWas = selRing.visible; selRing.visible = false;
    headPole.visible = false; frustumLines.visible = false;
    var out = [camTopObj, camLObj, camRObj].map(function (c) {
      renderer.render(scene, c);
      return renderer.domElement.toDataURL('image/jpeg', 0.85);
    });
    selRing.visible = ringWas; frustumLines.visible = true; headPole.visible = true;
    return out;
  }
  function stateVec() { return armL.q.concat([armL.gripOpen], armR.q, [armR.gripOpen]); }

  function setupEpisode() {
    /* Training data was collected in the studio room (inject.js setRoom('studio')),
       with head h~88-102/tilt~56-64/pan~-4..4 and zero arm-base offset.
       The page defaults to Christmas, so force the collection conditions or
       the model sees trees/snowman/warm light it never trained on. */
    setRoom('studio');
    state.head = { h: 95, tilt: 60, pan: 0 }; updateHeadCam();
    state.armOff = { lf: 0, ls: 0, rf: 0, rs: 0 };
    histLock = true; clearObjects(true); histLock = false;
    [armL, armR].forEach(function (arm) {
      arm.carry = null; arm.held = null; arm.loadTarget = 0; arm.floorY = null;
      arm.gripOpen = 1; arm.twist = 0; arm.gripAngleOff = 0;
      arm.vel.set(0, 0, 0);
      arm.cur.copy(arm.home); arm.pos.copy(arm.home); arm.target.copy(arm.home);
    });
    var ax, az, px, pz, tries = 0;
    do {  /* same randomization ranges as data collection */
      ax = -2.55 + Math.random() * 1.60; az = 0.35 + Math.random() * 1.10;
      px = -2.45 + Math.random() * 1.90; pz = 0.30 + Math.random() * 1.20;
    } while (Math.hypot(ax - px, az - pz) < 0.95 && ++tries < 50);
    var apple = addObject('apple', ax, az, Math.random() * 6.28, null, true);
    var plate = addObject('plate', px, pz, Math.random() * 6.28, null, true);
    select(null);
    return { apple: apple, plate: plate, step: 0, grasped: false, released: false };
  }

  function applyAction(act) {
    var q = armL.q.slice();
    for (var i = 0; i < 4; i++) {
      var target = Math.max(QMIN[i], Math.min(QMAX[i], act[i]));
      q[i] += Math.max(-MAX_DQ, Math.min(MAX_DQ, target - q[i]));
    }
    armL.cur.copy(fk(armL, q));
    armL.gripOpen = Math.max(0.25, Math.min(1, act[6]));
    /* grasp attach / release, mirroring the expert's contact geometry */
    var tip = new THREE.Vector3(); gripTip(armL, tip);
    var ap = ep.apple.group.position;
    if (!armL.carry && !ep.grasped &&
        armL.gripOpen <= contactOpen(ep.apple, armL) + 0.03 &&
        Math.hypot(tip.x - ap.x, tip.z - ap.z) < 0.30 && tip.y - ap.y < 0.55) {
      var prof = graspProfile(ep.apple, armL);
      armL.carry = { inst: ep.apple, dy: prof.dy, massN: 0.16, floorY: 0,
                     offX: prof.offX || 0, offZ: prof.offZ || 0,
                     baseRotY: ep.apple.group.rotation.y };
      armL.loadTarget = 1; ep.grasped = true;
      console.log('[ACT] grasp attached at step', ep.step);
    }
    if (armL.carry) {
      var pp = ep.plate.group.position;
      armL.carry.floorY = Math.hypot(ap.x - pp.x, ap.z - pp.z) < 0.35 ? pp.y + 0.055 : 0;
      if (armL.gripOpen > contactOpen(ep.apple, armL) + 0.12) {
        armL.carry = null; armL.loadTarget = 0; ep.released = true;
        console.log('[ACT] released at step', ep.step);
      }
    }
  }

  function checkDone() {
    var ap = ep.apple.group.position, pp = ep.plate.group.position;
    var d = Math.hypot(ap.x - pp.x, ap.z - pp.z);
    if (!armL.carry && ep.grasped && d < 0.30 && ap.y > 0.02 && ap.y < 0.16) {
      console.log('[ACT] SUCCESS in', (ep.step / 10).toFixed(1), 's, apple-plate dist', d.toFixed(3));
      stop('success', (ep.step/10).toFixed(1)+'s'); return true;
    }
    if (ep.step >= 300) { console.log('[ACT] timeout 30 s, apple-plate dist', d.toFixed(3)); stop('timeout'); return true; }
    return false;
  }

  function emitInfo(act, latencyMs) {
    if (!infoCb || !ep) return;
    var ap = ep.apple.group.position, pp = ep.plate.group.position;
    var contact = contactOpen(ep.apple, armL);
    try { infoCb({
      step: ep.step, elapsed: ep.step / 10,
      gripOpen: armL.gripOpen, contactOpen: contact, releaseOpen: contact + 0.12,
      q: [act[0], act[1], act[2], act[3]], gripTarget: act[6],
      dist: Math.hypot(ap.x - pp.x, ap.z - pp.z),
      graspState: armL.carry ? '已夹住' : (ep.released ? '已释放' : '未抓取'),
      latencyMs: latencyMs
    }); } catch (e) {}
  }

  var server = 'http://127.0.0.1:8765';
  function tick() {
    var body = JSON.stringify({ images: renderCams(), state: stateVec() });
    var t0 = performance.now();
    fetch(server + '/act', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: body })
      .then(function (r) { return r.json(); })
      .then(function (res) {
        if (!timer) return;
        ep.step++;
        applyAction(res.action);
        emitInfo(res.action, performance.now() - t0);
        if (!checkDone()) timer = setTimeout(tick, 100);
      })
      .catch(function (e) { console.error('[ACT] policy server unreachable:', e); stop('error', '连不上策略服务'); });
  }
  function start(opts) {
    if (opts && opts.server) server = opts.server;
    stop();
    ep = setupEpisode();
    state.running = true; state.runCancel = false;
    setStatus('connecting');
    fetch(server + '/reset', { method: 'POST' })
      .then(function (r) { if (!r.ok) throw new Error('reset ' + r.status);
        setStatus('running'); timer = setTimeout(tick, 50); })
      .catch(function (e) { console.error('[ACT] policy server unreachable:', e);
        stop('error', '连不上策略服务（确认 start.sh 正在运行）'); });
    console.log('[ACT] episode started; ACTDeploy.stop() to halt');
  }
  function stop(reason, detail) { if (timer) { clearTimeout(timer); timer = null; } state.running = false;
    setStatus(reason || 'stopped', detail); }

  window.ACTDeploy = { start: start, stop: stop, fk: fk,
    onStatus: function (cb) { statusCb = cb; },
    onInfo: function (cb) { infoCb = cb; },
    isRunning: function () { return !!timer; } };
  console.log('[ACT] loaded');
})();
