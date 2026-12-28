/* ACT closed-loop deployment for the LightManip page (apple -> plate, left arm).
   Usage:
     1. Train, then in the training folder:  python serve_policy.py --ckpt outputs/best.pt
     2. Open the LightManip page (the screw-version package page works; it is the
        same scene the data was collected in), open the browser console, paste
        this whole file, then run:   ACTDeploy.start()
     3. ACTDeploy.stop() to halt. Each start() randomizes apple/plate inside the
        same distribution the demonstrations were collected from.
     4. ACTDeploy.startBatch({count:20}) runs that many random-placement
        episodes back to back and reports success/grasp rates plus failure
        classes (panel button; per-episode lines + summary in the console
        under [ACT-EVAL]). stop() during a batch aborts the whole batch.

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
  var releaseAssist = true;   /* panel toggle; see checkAssist() */
  var statusCb = null, infoCb = null, evalCb = null;
  var batch = null;      /* active batch eval: {total, results, gapMs, maxSteps, server, gapTimer} */
  var lastEval = null;   /* summary + results of the last finished/aborted batch */
  var gen = 0;           /* bumped on every halt/start so stale fetch callbacks no-op */
  function setStatus(s, detail){ if(statusCb) try{ statusCb(s, detail||''); }catch(e){} }
  function emitEval(ev){ if(evalCb) try{ evalCb(ev); }catch(e){} }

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
             appleStart: { x: apple.group.position.x, z: apple.group.position.z },
             plateStart: { x: plate.group.position.x, z: plate.group.position.z },
             startQ: armL.q.slice(0, 4), startGrip: armL.gripOpen,
             returning: false, lastLatency: 0, note: note,
             stillSteps: 0, prevQ: null, assisting: false, assistUsed: false,
             assistGrip: 0, assistReleasedStep: -1, endReason: null };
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

  /* Release assist: the model can stall holding the apple at the plate edge
     (dist ~0.4, grip target never opens) because that state is absent from
     the demonstrations. If it is carrying, close to the plate, low, and the
     arm has been essentially still for ~1 s, force the gripper open smoothly
     while holding pose. Fast motion or high carry resets the still timer, so
     passing over the plate mid-transport never triggers it. */
  function checkAssist(modelGrip) {
    if (!releaseAssist || ep.assisting) return;
    var ap = ep.apple.group.position, pp = ep.plate.group.position;
    var d = Math.hypot(ap.x - pp.x, ap.z - pp.z);
    var dq = ep.prevQ ? Math.max.apply(null, armL.q.slice(0, 4).map(function (v, i) {
      return Math.abs(v - ep.prevQ[i]); })) : 1;
    var releaseOpen = contactOpen(ep.apple, armL) + 0.12;
    if (armL.carry && d < 0.45 && ap.y < 0.50 && dq < 0.015 && modelGrip <= releaseOpen) {
      ep.stillSteps++;
      if (ep.stillSteps >= 10) {
        ep.assisting = true; ep.assistUsed = true; ep.assistGrip = armL.gripOpen;
        console.log('[ACT] release assist triggered at step', ep.step,
                    'dist', d.toFixed(3), 'appleY', ap.y.toFixed(3));
        setStatus('assist', '距离 ' + d.toFixed(2));
      }
    } else ep.stillSteps = 0;
  }

  function checkDone() {
    var ap = ep.apple.group.position, pp = ep.plate.group.position;
    var d = Math.hypot(ap.x - pp.x, ap.z - pp.z);
    if (!armL.carry && ep.grasped && d < 0.30 && ap.y > 0.02 && ap.y < 0.16) {
      console.log('[ACT] SUCCESS in', (ep.step / 10).toFixed(1), 's, apple-plate dist', d.toFixed(3),
                  ep.assistUsed ? '(release assist)' : '');
      ep.endReason = 'success'; startReturn(); return true;
    }
    if (ep.assistReleasedStep >= 0 && ep.step - ep.assistReleasedStep >= 5) {
      /* assist let go but the apple settled at the plate edge: end the
         episode (with return) instead of stalling to timeout */
      console.log('[ACT] assist released at plate edge, dist', d.toFixed(3));
      ep.endReason = d < 0.30 ? 'success' : 'assist_edge';
      startReturn(); return true;
    }
    var maxSteps = ep.maxSteps || 300;
    if (ep.step >= maxSteps) { console.log('[ACT] timeout', (maxSteps / 10) + ' s, apple-plate dist', d.toFixed(3)); stop('timeout'); return true; }
    return false;
  }

  /* After success: lift clear of the plate/apple first, then ease back to
     this episode's start pose. No more /act requests during the return;
     stop() (panel button) interrupts it like any other phase. */
  function easeInOut(t) { return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2; }
  function startReturn() {
    ep.returning = true; ep.assisting = false;
    if (ep.endReason === 'assist_edge')
      setStatus('assist_returning', '距离 ' +
        Math.hypot(ep.apple.group.position.x - ep.plate.group.position.x,
                   ep.apple.group.position.z - ep.plate.group.position.z).toFixed(2));
    else setStatus('returning', (ep.step / 10).toFixed(1) + 's' + (ep.assistUsed ? '，释放辅助' : ''));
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
            if (ep.endReason === 'assist_edge')
              stop('assist_edge', '距离 ' +
                Math.hypot(ep.apple.group.position.x - ep.plate.group.position.x,
                           ep.apple.group.position.z - ep.plate.group.position.z).toFixed(2));
            else stop('success', (ep.step / 10).toFixed(1) + 's' + (ep.assistUsed ? '，释放辅助' : ''));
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
    var myGen = gen;
    var body = JSON.stringify({ images: renderCams(), state: stateVec() });
    var t0 = performance.now();
    fetch(server + '/act', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: body })
      .then(function (r) { return r.json(); })
      .then(function (res) {
        if (myGen !== gen || !timer) return;   /* stopped / superseded while in flight */
        ep.step++;
        var act = res.action;
        if (ep.assisting) {
          /* hold pose, ramp gripper open to 0.55 regardless of model output */
          ep.assistGrip = Math.min(0.55, ep.assistGrip + 0.07);
          act = armL.q.slice(0, 4).concat([0, 0, ep.assistGrip]);
        }
        applyAction(act);
        if (ep.assisting && !armL.carry && ep.assistReleasedStep < 0)
          ep.assistReleasedStep = ep.step;
        ep.lastLatency = performance.now() - t0;
        emitInfo(act, ep.lastLatency);
        checkAssist(res.action[6]);
        ep.prevQ = armL.q.slice(0, 4);
        if (!checkDone()) timer = setTimeout(tick, 100);
      })
      .catch(function (e) { if (myGen !== gen) return;
        console.error('[ACT] policy server unreachable:', e); stop('error', '连不上策略服务'); });
  }

  /* Low-level halt of the current episode only. Batch bookkeeping lives in
     stop()/finishBatchEpisode()/abortBatch() — never call stop() from inside
     start paths, or a batch would read it as a user abort. */
  function halt(reason, detail) {
    gen++;
    if (timer) { clearTimeout(timer); timer = null; }
    if (ep) ep.returning = false;
    state.running = false;
    setStatus(reason || 'stopped', detail);
  }

  function startEpisode(opts, fromBatch) {
    if (opts && opts.server) server = opts.server;
    gen++;
    if (timer) { clearTimeout(timer); timer = null; }
    if (ep) ep.returning = false;
    ep = setupEpisode(opts && opts.mode);
    if (ep.error) {
      var msg = ep.error; ep = null;
      if (fromBatch) abortBatch('error', msg); else setStatus('error', msg);
      return;
    }
    if (opts && opts.maxSteps) ep.maxSteps = opts.maxSteps;  /* test hook; panel keeps 300 */
    state.running = true; state.runCancel = false;
    setStatus('connecting');
    var myGen = gen;
    fetch(server + '/reset', { method: 'POST' })
      .then(function (r) { if (!r.ok) throw new Error('reset ' + r.status);
        if (myGen !== gen) return;
        setStatus('running', ep.note); timer = setTimeout(tick, 50); })
      .catch(function (e) { if (myGen !== gen) return;
        console.error('[ACT] policy server unreachable:', e);
        stop('error', '连不上策略服务（确认 start.sh 正在运行）'); });
    console.log('[ACT] episode started; ACTDeploy.stop() to halt');
  }
  function start(opts) {
    if (batch) abortBatch('user');   /* manual single start supersedes a batch */
    startEpisode(opts, false);
  }

  /* ---- batch evaluation ---- */
  function episodeResult(outcome) {
    var ap = ep.apple.group.position, pp = ep.plate.group.position;
    var success = outcome === 'success';
    return { index: batch ? batch.results.length + 1 : 1, outcome: outcome,
      success: success, grasped: ep.grasped, released: ep.released, steps: ep.step,
      assist: ep.assistUsed,
      finalDist: Math.hypot(ap.x - pp.x, ap.z - pp.z),
      appleStart: ep.appleStart, plateStart: ep.plateStart,
      failClass: success ? null : (ep.grasped ? '抓起未放入' : '未抓起') };
  }
  function summarize(results, total) {
    var s = { total: total, completed: results.length, successes: 0, graspedCount: 0,
              failNoGrasp: 0, failGraspNoPlace: 0, avgSuccessSteps: null, assistCount: 0 };
    var stepSum = 0;
    results.forEach(function (r) {
      if (r.success) { s.successes++; stepSum += r.steps; }
      if (r.grasped) s.graspedCount++;
      if (r.assist) s.assistCount++;
      if (r.failClass === '未抓起') s.failNoGrasp++;
      if (r.failClass === '抓起未放入') s.failGraspNoPlace++;
    });
    if (s.successes) s.avgSuccessSteps = stepSum / s.successes;
    return s;
  }
  function fmtPos(p) { return '(' + p.x.toFixed(2) + ',' + p.z.toFixed(2) + ')'; }
  function logEpisode(r, total) {
    console.log('[ACT-EVAL] ep ' + r.index + '/' + total + ' ' +
      (r.success ? 'success' : 'fail ' + r.failClass) +
      ' steps=' + r.steps + ' grasped=' + r.grasped + ' released=' + r.released +
      ' assist=' + !!r.assist +
      ' finalDist=' + r.finalDist.toFixed(3) +
      ' appleStart=' + fmtPos(r.appleStart) + ' plateStart=' + fmtPos(r.plateStart));
  }
  function logSummary(s, tag) {
    var pct = function (n) { return s.completed ? Math.round(100 * n / s.completed) + '%' : '—'; };
    console.log('[ACT-EVAL] summary' + (tag ? ' ' + tag : '') +
      ' completed=' + s.completed + '/' + s.total +
      ' success=' + s.successes + '/' + s.completed + ' (' + pct(s.successes) + ')' +
      ' grasped=' + s.graspedCount + '/' + s.completed + ' (' + pct(s.graspedCount) + ')' +
      ' fail未抓起=' + s.failNoGrasp + ' fail抓起未放入=' + s.failGraspNoPlace +
      ' assist=' + s.assistCount +
      ' avgSuccessSteps=' + (s.avgSuccessSteps === null ? '—' : s.avgSuccessSteps.toFixed(1)));
  }
  function evalEvent(type, extra) {
    var s = summarize(batch ? batch.results : lastEval.results,
                      batch ? batch.total : lastEval.summary.total);
    var ev = { type: type, total: s.total, completed: s.completed,
      current: Math.min(s.completed + 1, s.total), summary: s,
      results: (batch ? batch.results : lastEval.results).slice() };
    if (extra) for (var k in extra) ev[k] = extra[k];
    return ev;
  }
  function nextBatchEpisode() {
    if (!batch) return;
    emitEval(evalEvent('progress'));
    startEpisode({ mode: 'random', server: batch.server, maxSteps: batch.maxSteps }, true);
  }
  function finishBatchEpisode(reason, detail) {
    var b = batch;
    var r = episodeResult(reason);
    b.results.push(r);
    logEpisode(r, b.total);
    halt(reason, detail);   /* panel still sees batch active via onEval state */
    if (b.results.length >= b.total) {
      batch = null;
      lastEval = { summary: summarize(b.results, b.total), results: b.results, aborted: false };
      logSummary(lastEval.summary);
      emitEval(evalEvent('done'));
    } else {
      emitEval(evalEvent('progress'));
      b.gapTimer = setTimeout(function () { if (batch === b) nextBatchEpisode(); }, b.gapMs);
    }
  }
  function abortBatch(kind, detail) {   /* kind: 'user' | 'error' */
    var b = batch; if (!b) return;
    batch = null;
    if (b.gapTimer) { clearTimeout(b.gapTimer); b.gapTimer = null; }
    lastEval = { summary: summarize(b.results, b.total), results: b.results,
                 aborted: true, abortKind: kind, detail: detail || '' };
    halt(kind === 'error' ? 'error' : 'stopped',
         kind === 'error' ? detail : '评测已中断');
    logSummary(lastEval.summary, kind === 'error' ? 'aborted-error' : 'aborted');
    emitEval(evalEvent(kind === 'error' ? 'error' : 'aborted', { detail: detail || '' }));
  }
  function startBatch(opts) {
    opts = opts || {};
    if (batch) return;
    var count = parseInt(opts.count, 10);
    if (!(count >= 1)) count = 20;
    count = Math.min(count, 100);
    batch = { total: count, results: [],
              gapMs: opts.gapMs != null ? Math.max(0, opts.gapMs) : 800,
              maxSteps: opts.maxSteps || null, server: opts.server, gapTimer: null };
    console.log('[ACT-EVAL] batch started total=' + count + ' (random placement)');
    nextBatchEpisode();
  }

  /* stop() is the single funnel for episode endings, distinguished by reason:
     'success'/'timeout' = this episode finished (batch records + advances),
     'error' = policy server unreachable (batch aborts, no chain of failures),
     no reason/'stopped' = user pressed stop (batch aborts as a whole). */
  function stop(reason, detail) {
    if (batch) {
      if (reason === 'success' || reason === 'timeout' || reason === 'assist_edge') { finishBatchEpisode(reason, detail); return; }
      if (reason === 'error') { abortBatch('error', detail); return; }
      abortBatch('user', detail); return;
    }
    halt(reason || 'stopped', detail);
  }

  window.ACTDeploy = { start: start, stop: stop, startBatch: startBatch, fk: fk,
    onStatus: function (cb) { statusCb = cb; },
    onInfo: function (cb) { infoCb = cb; },
    onEval: function (cb) { evalCb = cb; },
    setReleaseAssist: function (v) { releaseAssist = !!v; },
    getReleaseAssist: function () { return releaseAssist; },
    isRunning: function () { return !!timer; },
    isBatchRunning: function () { return !!batch; },
    getLastEval: function () { return lastEval; } };
  console.log('[ACT] loaded');
})();
