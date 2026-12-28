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

  function setupEpisode(mode) {
    /* Training data was collected in the studio room (inject.js setRoom('studio')),
       with head h~88-102/tilt~56-64/pan~-4..4 and zero arm-base offset.
       The page defaults to Christmas, so force the collection conditions or
       the model sees trees/snowman/warm light it never trained on. */
    setRoom('studio');
    state.head = { h: 95, tilt: 60, pan: 0 }; updateHeadCam();
    state.armOff = { lf: 0, ls: 0, rf: 0, rs: 0 };
    var apple, plate, note = '';
    if (mode === 'current') {
      /* use the table as-is: nearest apple/plate to the left arm wins */
      var bp = armBasePos(armL);
      var pick = function (type) {
        var cands = state.objects.filter(function (o) { return o.type === type; });
        cands.sort(function (a, b) {
          var da = Math.hypot(a.group.position.x - bp.x, a.group.position.z - bp.z);
          var db = Math.hypot(b.group.position.x - bp.x, b.group.position.z - bp.z);
          return da - db;
        });
        return { inst: cands[0] || null, count: cands.length };
      };
      var pa = pick('apple'), pp2 = pick('plate');
      if (!pa.inst || !pp2.inst) {
        var missing = [!pa.inst && '苹果', !pp2.inst && '盘子'].filter(Boolean).join('和');
        return { error: '桌面上没有' + missing + '，请先从物体库添加' };
      }
      apple = pa.inst; plate = pp2.inst;
      var d0 = Math.hypot(apple.group.position.x - plate.group.position.x,
                          apple.group.position.z - plate.group.position.z);
      if (d0 < 0.30) return { error: '苹果已经在盘子里了，请把苹果挪远一点再开始' };
      if (pa.count > 1 || pp2.count > 1)
        note = '多个苹果/盘子，已选离左臂最近的';
    } else {
      histLock = true; clearObjects(true); histLock = false;
      var ax, az, px, pz, tries = 0;
      do {  /* same randomization ranges as data collection */
        ax = -2.95 + Math.random() * 2.40; az = 0.05 + Math.random() * 1.70;
        px = -2.85 + Math.random() * 2.60; pz = 0.00 + Math.random() * 1.80;
      } while ((Math.hypot(ax - px, az - pz) < 0.70 ||
                !reachable(armL, new THREE.Vector3(ax, 0.155, az)) ||
                !reachable(armL, new THREE.Vector3(px, 0.21, pz))) && ++tries < 200);
      apple = addObject('apple', ax, az, Math.random() * 6.28, null, true);
      plate = addObject('plate', px, pz, Math.random() * 6.28, null, true);
    }
    [armL, armR].forEach(function (arm) {
      arm.carry = null; arm.held = null; arm.loadTarget = 0; arm.floorY = null;
      arm.gripOpen = 1; arm.twist = 0; arm.gripAngleOff = 0;
      arm.vel.set(0, 0, 0);
      arm.cur.copy(arm.home); arm.pos.copy(arm.home); arm.target.copy(arm.home);
    });
    select(null);
    /* record this episode's start pose so the arm can return to it after
       a successful placement; grip starts at the expert's ~0.92 opening */
    armL.gripOpen = 0.92;
    solveArm(armL, armL.home);
    return { apple: apple, plate: plate, step: 0, grasped: false, released: false,
             startQ: armL.q.slice(0, 4), startGrip: armL.gripOpen,
             returning: false, lastLatency: 0, note: note };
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
      startReturn(); return true;
    }
    if (ep.step >= 300) { console.log('[ACT] timeout 30 s, apple-plate dist', d.toFixed(3)); stop('timeout'); return true; }
    return false;
  }

  /* After success: lift clear of the plate/apple first, then ease back to
     this episode's start pose. No more /act requests during the return;
     stop() (panel button) interrupts it like any other phase. */
  function easeInOut(t) { return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; }
  function startReturn() {
    ep.returning = true;
    setStatus('returning', (ep.step / 10).toFixed(1) + 's');
    var liftFrom = armL.cur.clone();
    var liftTo = liftFrom.clone(); liftTo.y += 0.55;
    var phase = 0, t = 0;              /* phase 0: lift 0.6s, phase 1: return 1.4s, phase 2: settle */
    var qFrom = null, gripFrom = armL.gripOpen;
    function returnTick() {
      if (!ep || !ep.returning) return;
      t += 0.1;
      if (phase === 0) {
        var k = easeInOut(Math.min(t / 0.6, 1));
        armL.cur.lerpVectors(liftFrom, liftTo, k);
        armL.gripOpen = gripFrom + (ep.startGrip - gripFrom) * k;
        emitInfo(armL.q.concat([0, 0, armL.gripOpen]), ep.lastLatency);
        if (t >= 0.6) { phase = 1; t = 0; qFrom = armL.q.slice(0, 4); gripFrom = armL.gripOpen; }
      } else {
        var dur = phase === 1 ? 1.4 : 1.0;
        var k2 = easeInOut(Math.min(t / dur, 1));
        var act = [0, 0, 0, 0, 0, 0, gripFrom + (ep.startGrip - gripFrom) * k2];
        for (var i = 0; i < 4; i++) act[i] = qFrom[i] + (ep.startQ[i] - qFrom[i]) * k2;
        applyAction(act);
        emitInfo(act, ep.lastLatency);
        if (phase === 1 && t >= dur) { phase = 2; t = 0; qFrom = armL.q.slice(0, 4); gripFrom = armL.gripOpen; }
        else if (phase === 2) {
          var err = Math.max.apply(null, ep.startQ.map(function (v, i) { return Math.abs(armL.q[i] - v); }));
          if (err < 0.01 || t >= dur) {
            ep.returning = false;
            console.log('[ACT] returned to start pose, q err', err.toFixed(4));
            stop('success', (ep.step / 10).toFixed(1) + 's');
            return;
          }
        }
      }
      timer = setTimeout(returnTick, 100);
    }
    timer = setTimeout(returnTick, 100);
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
        ep.lastLatency = performance.now() - t0;
        emitInfo(res.action, ep.lastLatency);
        if (!checkDone()) timer = setTimeout(tick, 100);
      })
      .catch(function (e) { console.error('[ACT] policy server unreachable:', e); stop('error', '连不上策略服务'); });
  }
  function start(opts) {
    if (opts && opts.server) server = opts.server;
    stop();
    ep = setupEpisode(opts && opts.mode);
    if (ep.error) { setStatus('error', ep.error); ep = null; return; }
    state.running = true; state.runCancel = false;
    setStatus('connecting');
    fetch(server + '/reset', { method: 'POST' })
      .then(function (r) { if (!r.ok) throw new Error('reset ' + r.status);
        setStatus('running', ep.note); timer = setTimeout(tick, 50); })
      .catch(function (e) { console.error('[ACT] policy server unreachable:', e);
        stop('error', '连不上策略服务（确认 start.sh 正在运行）'); });
    console.log('[ACT] episode started; ACTDeploy.stop() to halt');
  }
  function stop(reason, detail) { if (timer) { clearTimeout(timer); timer = null; }
    if (ep) ep.returning = false;
    state.running = false;
    setStatus(reason || 'stopped', detail); }

  window.ACTDeploy = { start: start, stop: stop, fk: fk,
    onStatus: function (cb) { statusCb = cb; },
    onInfo: function (cb) { infoCb = cb; },
    isRunning: function () { return !!timer; } };
  console.log('[ACT] loaded');
})();
