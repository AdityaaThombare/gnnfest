/* Pure-JS port of src/rules.py + src/propagation.py for the offline Live Sandbox tab.
 * Works both in browser (window.SandboxEngine) and Node.js (module.exports).
 * Rules and propagation only; the trained XGBoost model is not used here.
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.SandboxEngine = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // Default sandbox rule parameters ported from config.yaml / selected_rules.json
  // (using accessible hub threshold=3 and rapid pass-through ratio=0.80/1.5 for 5-6 account demos)
  const DEFAULT_RULES_CFG = {
    cycle: { max_length: 6, window_hours: 72 },
    rapid_pass_through: { window_hours: 6, min_ratio: 0.80, min_received_amount: 100.0 },
    fan_in_fan_out_hub: { window_hours: 24, min_distinct_senders: 3, min_distinct_receivers: 3 },
    layering_chain: { min_hops: 3, max_gap_minutes: 4320, max_depth_cap: 12, amount_tolerance: 0.1 },
    propagation: { decay_factor: 0.5, max_hops: 3, window_hours: 168, seed_weight: 1.0 },
  };

  const PRESETS = {
    circular_flow: {
      name: "Circular Flow (4-Account Cycle)",
      description: "Funds leave MULE_A, hop through MULE_B -> MULE_C -> MULE_D, and return to MULE_A within 4 hours.",
      transfers: [
        { sender: "MULE_A", receiver: "MULE_B", amount: 12500, timestamp: "2022-09-10 09:00" },
        { sender: "MULE_B", receiver: "MULE_C", amount: 12200, timestamp: "2022-09-10 10:15" },
        { sender: "MULE_C", receiver: "MULE_D", amount: 11900, timestamp: "2022-09-10 11:30" },
        { sender: "MULE_D", receiver: "MULE_A", amount: 11600, timestamp: "2022-09-10 12:45" },
        { sender: "CUST_1", receiver: "MERCH_1", amount: 250, timestamp: "2022-09-10 13:00" },
      ],
    },
    layering_chain: {
      name: "Layering Chain (4-Hop Rapid Split)",
      description: "Rapid 4-hop chain (L0 -> L1 -> L2 -> L3 -> L4) with ~3% decay per hop within 10% tolerance.",
      transfers: [
        { sender: "L0", receiver: "L1", amount: 20000, timestamp: "2022-09-10 08:00" },
        { sender: "L1", receiver: "L2", amount: 19600, timestamp: "2022-09-10 08:25" },
        { sender: "L2", receiver: "L3", amount: 19200, timestamp: "2022-09-10 08:50" },
        { sender: "L3", receiver: "L4", amount: 18800, timestamp: "2022-09-10 09:15" },
        { sender: "NORM_X", receiver: "NORM_Y", amount: 400, timestamp: "2022-09-10 09:30" },
      ],
    },
    mule_hub: {
      name: "Mule Hub (Fan-In / Fan-Out)",
      description: "3 distinct senders fund MULE_HUB, which disperses funds to 3 distinct receivers within 2 hours.",
      transfers: [
        { sender: "SRC_1", receiver: "MULE_HUB", amount: 5000, timestamp: "2022-09-10 10:00" },
        { sender: "SRC_2", receiver: "MULE_HUB", amount: 5200, timestamp: "2022-09-10 10:15" },
        { sender: "SRC_3", receiver: "MULE_HUB", amount: 4800, timestamp: "2022-09-10 10:30" },
        { sender: "MULE_HUB", receiver: "DST_1", amount: 4900, timestamp: "2022-09-10 11:00" },
        { sender: "MULE_HUB", receiver: "DST_2", amount: 4950, timestamp: "2022-09-10 11:15" },
        { sender: "MULE_HUB", receiver: "DST_3", amount: 4850, timestamp: "2022-09-10 11:30" },
      ],
    },
  };

  function parseTimestampSec(tsStr) {
    // Parse "YYYY-MM-DD HH:MM" or "YYYY/MM/DD HH:MM" as UTC seconds deterministically
    const s = String(tsStr || "").trim().replace(/\//g, "-");
    const m = s.match(/^(\d{4})-(\d{1,2})-(\d{1,2})[T\s](\d{1,2}):(\d{2})(?::(\d{2}))?$/);
    if (!m) {
      const d = new Date(s);
      return Number.isFinite(d.getTime()) ? Math.floor(d.getTime() / 1000) : 0;
    }
    return Math.floor(
      Date.UTC(
        Number(m[1]),
        Number(m[2]) - 1,
        Number(m[3]),
        Number(m[4]),
        Number(m[5]),
        Number(m[6] || 0)
      ) / 1000
    );
  }

  function findShortestPath(outAdj, start, target, maxHops) {
    if (maxHops < 1) return null;
    const outStart = outAdj.get(start);
    if (!outStart || outStart.size === 0) return null;
    if (outStart.has(target)) return [start, target];
    if (maxHops === 1) return null;

    const queue = [[start, [start]]];
    const seen = new Set([start]);
    while (queue.length > 0) {
      const [curr, path] = queue.shift();
      if (path.length - 1 >= maxHops) continue;
      const nbrs = outAdj.get(curr);
      if (!nbrs) continue;
      for (const nxt of nbrs) {
        if (nxt === target) return path.concat([target]);
        if (!seen.has(nxt)) {
          seen.add(nxt);
          if (seen.size > 2000) return null;
          queue.push([nxt, path.concat([nxt])]);
        }
      }
    }
    return null;
  }

  function evaluateTransactions(rawTransfers, customCfg) {
    const cfg = {
      cycle: Object.assign({}, DEFAULT_RULES_CFG.cycle, (customCfg && customCfg.cycle) || {}),
      rapid_pass_through: Object.assign(
        {},
        DEFAULT_RULES_CFG.rapid_pass_through,
        (customCfg && customCfg.rapid_pass_through) || {}
      ),
      fan_in_fan_out_hub: Object.assign(
        {},
        DEFAULT_RULES_CFG.fan_in_fan_out_hub,
        (customCfg && customCfg.fan_in_fan_out_hub) || {}
      ),
      layering_chain: Object.assign(
        {},
        DEFAULT_RULES_CFG.layering_chain,
        (customCfg && customCfg.layering_chain) || {}
      ),
      propagation: Object.assign(
        {},
        DEFAULT_RULES_CFG.propagation,
        (customCfg && customCfg.propagation) || {}
      ),
    };

    // Sort chronologically (stable)
    const txs = rawTransfers.map((tx, idx) => ({
      orig_idx: idx,
      sender: String(tx.sender || "").trim(),
      receiver: String(tx.receiver || "").trim(),
      amount: Number(tx.amount) || 0,
      timestamp: String(tx.timestamp || "").trim(),
      ts_sec: parseTimestampSec(tx.timestamp),
    }));
    txs.sort((a, b) => a.ts_sec - b.ts_sec || a.orig_idx - b.orig_idx);

    const n = txs.length;
    const cycWinSec = Math.round(cfg.cycle.window_hours * 3600);
    const ptWinSec = Math.round(cfg.rapid_pass_through.window_hours * 3600);
    const hubWinSec = Math.round(cfg.fan_in_fan_out_hub.window_hours * 3600);
    const chainMaxGapSec = Math.round(cfg.layering_chain.max_gap_minutes * 60);

    // Past-only state (strictly ts < t)
    const cycleEvents = [];
    const cycleCounts = new Map();
    const outAdj = new Map();

    const ptInQ = new Map();
    const ptOutQ = new Map();
    const hubInQ = new Map();
    const hubOutQ = new Map();
    const chainInQ = new Map();

    const txDepth = new Array(n).fill(1);
    const txPrevIdx = new Array(n).fill(-1);

    function incAdj(u, v) {
      const key = `${u}\0${v}`;
      const prev = cycleCounts.get(key) || 0;
      cycleCounts.set(key, prev + 1);
      if (prev === 0) {
        if (!outAdj.has(u)) outAdj.set(u, new Set());
        outAdj.get(u).add(v);
      }
    }
    function decAdj(u, v) {
      const key = `${u}\0${v}`;
      const next = (cycleCounts.get(key) || 0) - 1;
      if (next <= 0) {
        cycleCounts.delete(key);
        if (outAdj.has(u)) outAdj.get(u).delete(v);
      } else {
        cycleCounts.set(key, next);
      }
    }

    function flushTx(j) {
      const tj = txs[j].ts_sec;
      const uj = txs[j].sender;
      const vj = txs[j].receiver;
      const ap = txs[j].amount;

      if (uj !== vj) {
        cycleEvents.push([tj, uj, vj]);
        incAdj(uj, vj);
      }
      if (!ptInQ.has(vj)) ptInQ.set(vj, []);
      ptInQ.get(vj).push([tj, ap]);
      if (!ptOutQ.has(uj)) ptOutQ.set(uj, []);
      ptOutQ.get(uj).push([tj, ap]);

      if (!hubInQ.has(vj)) hubInQ.set(vj, []);
      hubInQ.get(vj).push([tj, uj]);
      if (!hubOutQ.has(uj)) hubOutQ.set(uj, []);
      hubOutQ.get(uj).push([tj, vj]);

      if (!chainInQ.has(vj)) chainInQ.set(vj, []);
      chainInQ.get(vj).push([tj, uj, ap, txDepth[j], j]);
    }

    const results = [];
    let flushIdx = 0;

    for (let i = 0; i < n; i++) {
      const t = txs[i].ts_sec;
      while (flushIdx < i && txs[flushIdx].ts_sec < t) {
        flushTx(flushIdx);
        flushIdx += 1;
      }

      const u = txs[i].sender;
      const v = txs[i].receiver;
      const ap = txs[i].amount;
      const reasons = [];

      // 1. CYCLE
      while (cycleEvents.length > 0 && cycleEvents[0][0] < t - cycWinSec) {
        const [, eu, ev] = cycleEvents.shift();
        decAdj(eu, ev);
      }
      let ruleCycle = false;
      let cycleLen = 0;
      if (u !== v && cfg.cycle.max_length >= 2) {
        const path = findShortestPath(outAdj, v, u, cfg.cycle.max_length - 1);
        if (path !== null) {
          ruleCycle = true;
          cycleLen = path.length;
          const fullNodes = [u].concat(path);
          reasons.push(`CYCLE(len=${cycleLen}, path=${fullNodes.join("->")})`);
        }
      }

      // 2. RAPID_PASS_THROUGH
      const ptMinT = t - ptWinSec;
      const inList = (ptInQ.get(u) || []).filter(([ts]) => ts >= ptMinT);
      ptInQ.set(u, inList);
      const outList = (ptOutQ.get(u) || []).filter(([ts]) => ts >= ptMinT);
      ptOutQ.set(u, outList);

      const recvU = inList.reduce((acc, [, amt]) => acc + amt, 0);
      const sentUPast = outList.reduce((acc, [, amt]) => acc + amt, 0);
      let rulePt = false;
      let ptRatio = 0;
      if (recvU >= cfg.rapid_pass_through.min_received_amount) {
        ptRatio = (sentUPast + ap) / recvU;
        if (ptRatio >= cfg.rapid_pass_through.min_ratio) {
          rulePt = true;
          reasons.push(
            `RAPID_PASS_THROUGH(sender=${u}, ratio=${ptRatio.toFixed(2)}, recv=${recvU.toFixed(0)})`
          );
        }
      }

      // 3. FAN_IN_FAN_OUT_HUB
      const hubMinT = t - hubWinSec;
      const uInSet = new Set(
        (hubInQ.get(u) || []).filter(([ts]) => ts >= hubMinT).map(([, acc]) => acc)
      );
      const uOutSet = new Set(
        (hubOutQ.get(u) || []).filter(([ts]) => ts >= hubMinT).map(([, acc]) => acc)
      );
      const vInSet = new Set(
        (hubInQ.get(v) || []).filter(([ts]) => ts >= hubMinT).map(([, acc]) => acc)
      );
      const vOutSet = new Set(
        (hubOutQ.get(v) || []).filter(([ts]) => ts >= hubMinT).map(([, acc]) => acc)
      );

      const uIn = uInSet.size;
      const uOut = uOutSet.size + (uOutSet.has(v) ? 0 : 1);
      const vIn = vInSet.size + (vInSet.has(u) ? 0 : 1);
      const vOut = vOutSet.size;

      const uHub =
        uIn >= cfg.fan_in_fan_out_hub.min_distinct_senders &&
        uOut >= cfg.fan_in_fan_out_hub.min_distinct_receivers;
      const vHub =
        vIn >= cfg.fan_in_fan_out_hub.min_distinct_senders &&
        vOut >= cfg.fan_in_fan_out_hub.min_distinct_receivers;
      const ruleHub = uHub || vHub;
      if (ruleHub) {
        const parts = [];
        if (uHub) parts.push(`${u}(in=${uIn},out=${uOut})`);
        if (vHub) parts.push(`${v}(in=${vIn},out=${vOut})`);
        reasons.push(`FAN_IN_FAN_OUT_HUB(${parts.join(", ")})`);
      }

      // 4. LAYERING_CHAIN
      const chMinT = t - chainMaxGapSec;
      let bestDepth = 1;
      let bestPrev = -1;
      const chList = (chainInQ.get(u) || []).filter(([ts]) => ts >= chMinT);
      chainInQ.set(u, chList);
      for (const [, prevFrom, prevRecv, dIn, prevIdx] of chList) {
        if (prevFrom === v || prevFrom === u) continue;
        const tol = cfg.layering_chain.amount_tolerance * Math.max(Math.abs(prevRecv), 1e-6);
        if (Math.abs(ap - prevRecv) > tol) continue;
        const cand = Math.min(dIn + 1, cfg.layering_chain.max_depth_cap);
        if (cand > bestDepth) {
          bestDepth = cand;
          bestPrev = prevIdx;
        }
      }
      txDepth[i] = bestDepth;
      txPrevIdx[i] = bestPrev;

      let ruleChain = false;
      if (bestDepth >= cfg.layering_chain.min_hops) {
        ruleChain = true;
        const chainIdx = [i];
        let cur = bestPrev;
        const seen = new Set([i]);
        while (cur !== -1 && !seen.has(cur) && chainIdx.length < cfg.layering_chain.max_depth_cap) {
          chainIdx.push(cur);
          seen.add(cur);
          cur = txPrevIdx[cur];
        }
        chainIdx.reverse();
        const chAccounts = [txs[chainIdx[0]].sender].concat(chainIdx.map((idx) => txs[idx].receiver));
        reasons.push(`LAYERING_CHAIN(hops=${bestDepth}, path=${chAccounts.join("->")})`);
      }

      results.push({
        tx_index: i,
        orig_idx: txs[i].orig_idx,
        sender: u,
        receiver: v,
        amount: ap,
        timestamp: txs[i].timestamp,
        rule_CYCLE: ruleCycle,
        rule_RAPID_PASS_THROUGH: rulePt,
        rule_FAN_IN_FAN_OUT_HUB: ruleHub,
        rule_LAYERING_CHAIN: ruleChain,
        rule_ANY: ruleCycle || rulePt || ruleHub || ruleChain,
        cycle_length: cycleLen,
        chain_depth: bestDepth,
        pass_through_ratio: Number(ptRatio.toFixed(3)),
        reason: reasons.join(" | ") || "NONE",
      });
    }

    // Risk Propagation (label-free, seeded by accounts in rule-triggered transactions, decay per hop)
    const adjUndir = new Map();
    const accountsSet = new Set();
    for (const r of results) {
      accountsSet.add(r.sender);
      accountsSet.add(r.receiver);
      if (!adjUndir.has(r.sender)) adjUndir.set(r.sender, new Set());
      if (!adjUndir.has(r.receiver)) adjUndir.set(r.receiver, new Set());
      if (r.sender !== r.receiver) {
        adjUndir.get(r.sender).add(r.receiver);
        adjUndir.get(r.receiver).add(r.sender);
      }
    }

    const accountRisk = new Map();
    for (const acc of accountsSet) accountRisk.set(acc, { direct: 0, propagated: 0, total: 0 });

    const decay = cfg.propagation.decay_factor;
    const maxHops = cfg.propagation.max_hops;
    const seedWeight = cfg.propagation.seed_weight;

    for (const r of results) {
      if (!r.rule_ANY) continue;
      const seeds = r.sender === r.receiver ? [r.sender] : [r.sender, r.receiver];
      for (const sAcc of seeds) {
        const entry = accountRisk.get(sAcc);
        entry.direct += seedWeight;
        entry.total += seedWeight;

        const visited = new Set([sAcc]);
        const q = [[sAcc, 0]];
        while (q.length > 0) {
          const [curr, depth] = q.shift();
          if (depth >= maxHops) continue;
          const nextD = depth + 1;
          const val = seedWeight * Math.pow(decay, nextD);
          for (const nb of adjUndir.get(curr) || []) {
            if (visited.has(nb)) continue;
            visited.add(nb);
            const nbEntry = accountRisk.get(nb);
            nbEntry.propagated += val;
            nbEntry.total += val;
            q.push([nb, nextD]);
          }
        }
      }
    }

    const propagationSummary = Array.from(accountsSet)
      .map((acc) => {
        const st = accountRisk.get(acc);
        return {
          account: acc,
          direct_seed_risk: Number(Math.log1p(st.direct).toFixed(4)),
          propagated_risk: Number(Math.log1p(st.total).toFixed(4)),
          raw_score: Number(st.total.toFixed(3)),
        };
      })
      .sort((a, b) => b.propagated_risk - a.propagated_risk || a.account.localeCompare(b.account));

    return { results, propagationSummary, config: cfg };
  }

  return { DEFAULT_RULES_CFG, PRESETS, evaluateTransactions };
});
