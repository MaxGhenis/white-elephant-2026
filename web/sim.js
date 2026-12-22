/**
 * Fast in-browser White Elephant Monte Carlo engine + exact Hungarian optimal matcher.
 * Mirrors engine.py & baselines.py for instant live browser sweeps.
 */

window.WESim = (function () {
  // Mulberry32 deterministic PRNG
  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a |= 0;
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function shuffle(arr, rng) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = a[i];
      a[i] = a[j];
      a[j] = tmp;
    }
    return a;
  }

  // Exact Kuhn-Munkres (Hungarian) maximum-weight bipartite matching for N x N matrix
  function hungarianMaxMean(U) {
    const n = U.length;
    let maxVal = -Infinity;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (U[i][j] > maxVal) maxVal = U[i][j];
      }
    }
    // Convert max to min cost >= 0 (1-indexed)
    const u = new Float64Array(n + 1);
    const v = new Float64Array(n + 1);
    const p = new Int32Array(n + 1);
    const way = new Int32Array(n + 1);

    for (let i = 1; i <= n; i++) {
      p[0] = i;
      let j0 = 0;
      const minv = new Float64Array(n + 1);
      minv.fill(Infinity);
      const used = new Uint8Array(n + 1);
      do {
        used[j0] = 1;
        const i0 = p[j0];
        let delta = Infinity;
        let j1 = 0;
        for (let j = 1; j <= n; j++) {
          if (!used[j]) {
            const cur = maxVal - U[i0 - 1][j - 1] - u[i0] - v[j];
            if (cur < minv[j]) {
              minv[j] = cur;
              way[j] = j0;
            }
            if (minv[j] < delta) {
              delta = minv[j];
              j1 = j;
            }
          }
        }
        for (let j = 0; j <= n; j++) {
          if (used[j]) {
            u[p[j]] += delta;
            v[j] -= delta;
          } else {
            minv[j] -= delta;
          }
        }
        j0 = j1;
      } while (p[j0] !== 0);
      do {
        const j1 = way[j0];
        p[j0] = p[j1];
        j0 = j1;
      } while (j0 !== 0);
    }

    let total = 0;
    for (let j = 1; j <= n; j++) {
      total += U[p[j] - 1][j - 1];
    }
    return total / n;
  }

  function ghoshMahdianThetas(n) {
    const theta = new Float64Array(n);
    theta[0] = 0.5;
    for (let k = 1; k < n; k++) {
      theta[k] = theta[k - 1] - (theta[k - 1] * theta[k - 1]) / 2;
    }
    const rev = new Float64Array(n);
    for (let k = 0; k < n; k++) rev[k] = theta[n - 1 - k];
    return rev;
  }

  function chooseMove(strategy, seat, Urow, stealable, opened, unopenedCount, steals, maxSteals, socialCost, gmThetas, rng) {
    if (stealable.length === 0) return { action: "open", giftId: null };

    let bestG = stealable[0];
    let bestV = Urow[bestG];
    for (let i = 1; i < stealable.length; i++) {
      const g = stealable[i];
      if (Urow[g] > bestV) {
        bestV = Urow[g];
        bestG = g;
      }
    }

    if (strategy === "never_steal") return { action: "open", giftId: null };
    if (strategy === "always_steal") return { action: "steal", giftId: bestG };

    if (strategy === "naive_2013") {
      const p = stealable.length / (stealable.length + unopenedCount);
      return rng() < p ? { action: "steal", giftId: bestG } : { action: "open", giftId: null };
    }

    let meanOpen = 0;
    for (let i = 0; i < opened.length; i++) meanOpen += Urow[opened[i]];
    meanOpen /= opened.length;

    if (strategy === "casselman_mean" || strategy === "social_cost") {
      return bestV > meanOpen + socialCost ? { action: "steal", giftId: bestG } : { action: "open", giftId: null };
    }

    if (strategy === "fixed_mean") {
      return bestV > 30.0 + socialCost ? { action: "steal", giftId: bestG } : { action: "open", giftId: null };
    }

    if (strategy === "eb_opt") {
      // Canonical EB-OPT matching bayesian_strategies.py:make_eb_opt_policy
      const k = opened.length;
      const kappa = 1.5;
      const priorMean = 30.0;
      const muHat = (kappa * priorMean + k * meanOpen) / (kappa + k);
      const baseLen = k + 1;
      const baseMean = (k * meanOpen + priorMean) / baseLen;
      let varSum = (priorMean - baseMean) * (priorMean - baseMean);
      for (let i = 0; i < k; i++) {
        const d = Urow[opened[i]] - baseMean;
        varSum += d * d;
      }
      const sigmaHat = baseLen >= 2 ? Math.sqrt(varSum / (baseLen - 1)) : Math.max(1e-6, 0.3 * Math.abs(muHat));
      const n = Urow.length;
      const fracLeft = (unopenedCount - 1) / Math.max(1, n - 1);
      const thresh = muHat - 0.28 * sigmaHat * fracLeft + socialCost;

      let pickG = -1;
      let pickScore = thresh;
      for (let i = 0; i < stealable.length; i++) {
        const g = stealable[i];
        const v = Urow[g];
        const st = steals[g];
        let score;
        if (maxSteals < 999 && st === maxSteals - 1) {
          score = v >= muHat ? v + 0.25 * sigmaHat : v - 0.25 * sigmaHat * fracLeft;
        } else if (maxSteals < 999) {
          score = v - (v >= muHat ? 0.12 * sigmaHat * (st / maxSteals) : 0.0);
        } else {
          score = v;
        }
        if (score > pickScore) {
          pickScore = score;
          pickG = g;
        }
      }
      return pickG >= 0 ? { action: "steal", giftId: pickG } : { action: "open", giftId: null };
    }

    if (strategy === "freeze_lock") {
      let bestLock = -1;
      let bestLockV = -Infinity;
      for (let i = 0; i < stealable.length; i++) {
        const g = stealable[i];
        if (steals[g] === maxSteals - 1 && Urow[g] > bestLockV) {
          bestLockV = Urow[g];
          bestLock = g;
        }
      }
      if (bestLock >= 0 && bestLockV > meanOpen + socialCost) {
        return { action: "steal", giftId: bestLock };
      }
      return bestV > meanOpen + socialCost ? { action: "steal", giftId: bestG } : { action: "open", giftId: null };
    }

    if (strategy === "ghosh_mahdian") {
      const n = Urow.length;
      const idx = Math.max(0, Math.min(n - 1, n - unopenedCount));
      const thresh = 60 * gmThetas[idx];
      return bestV > thresh + socialCost ? { action: "steal", giftId: bestG } : { action: "open", giftId: null };
    }

    return { action: "open", giftId: null };
  }

  function runBatch(cfg) {
    const {
      nPlayers = 8,
      alpha = 0.5,
      strategy = "casselman_mean",
      maxSteals = 3,
      p1Bonus = false,
      stealRestriction = "once_per_round",
      socialCost = 0,
      nRuns = 1200,
      seed = 2026,
    } = cfg;

    const rng = mulberry32(seed);
    const gmThetas = ghoshMahdianThetas(nPlayers);
    const seatSum = new Float64Array(nPlayers);
    const seatFav = new Float64Array(nPlayers);
    const seatWorst = new Float64Array(nPlayers);

    let sumMeanU = 0;
    let sumRandU = 0;
    let sumOptU = 0;
    let sumSurplus = 0;
    let validSurplusCount = 0;
    let sumSteals = 0;
    let sumEnvy = 0;
    let sumSwap = 0;
    let allocGainSum = 0;
    let allocStealCount = 0;

    for (let run = 0; run < nRuns; run++) {
      // Generate N x N utility matrix on $0-$60 scale
      const gCommon = new Float64Array(nPlayers);
      for (let j = 0; j < nPlayers; j++) gCommon[j] = rng();
      const U = new Array(nPlayers);
      let uTotal = 0;
      for (let i = 0; i < nPlayers; i++) {
        const row = new Float64Array(nPlayers);
        for (let j = 0; j < nPlayers; j++) {
          const val = 60 * (alpha * gCommon[j] + (1 - alpha) * rng());
          row[j] = val;
          uTotal += val;
        }
        U[i] = row;
      }

      const randMean = uTotal / (nPlayers * nPlayers);
      const optMean = hungarianMaxMean(U);
      sumRandU += randMean;
      sumOptU += optMean;

      const pile = shuffle(Array.from({ length: nPlayers }, (_, k) => k), rng);
      let pileIdx = 0;
      const owner = new Int32Array(nPlayers).fill(-1);
      const steals = new Int32Array(nPlayers);
      const stolenR = new Uint8Array(nPlayers);
      let justStolen = -1;

      for (let round = 0; round < nPlayers; round++) {
        stolenR.fill(0);
        justStolen = -1;
        let seat = round;
        let chain = 0;

        while (true) {
          const stealable = [];
          const opened = [];
          for (let g = 0; g < nPlayers; g++) {
            if (owner[g] >= 0) {
              opened.push(g);
              if (
                chain < 50 &&
                owner[g] !== seat &&
                steals[g] < maxSteals &&
                !(stealRestriction === "once_per_round" && stolenR[g]) &&
                !(stealRestriction === "no_immediate_steal_back" && justStolen === g)
              ) {
                stealable.push(g);
              }
            }
          }
          const unopenedCount = nPlayers - pileIdx;
          const mv = chooseMove(
            strategy,
            seat,
            U[seat],
            stealable,
            opened,
            unopenedCount,
            steals,
            maxSteals,
            socialCost,
            gmThetas,
            rng
          );

          if (mv.action === "steal" && mv.giftId !== null) {
            const g = mv.giftId;
            const victim = owner[g];
            allocGainSum += U[seat][g] - U[victim][g];
            allocStealCount += 1;
            owner[g] = seat;
            steals[g] += 1;
            stolenR[g] = 1;
            justStolen = g;
            seat = victim;
            chain += 1;
          } else {
            const g = pile[pileIdx++];
            owner[g] = seat;
            justStolen = -1;
            break;
          }
        }
      }

      if (p1Bonus) {
        let p1Gift = -1;
        for (let g = 0; g < nPlayers; g++) if (owner[g] === 0) p1Gift = g;
        let bestG = -1;
        let bestV = -Infinity;
        for (let g = 0; g < nPlayers; g++) {
          if (owner[g] !== 0 && steals[g] < maxSteals && U[0][g] > bestV) {
            bestV = U[0][g];
            bestG = g;
          }
        }
        if (bestG >= 0 && bestV > U[0][p1Gift] + socialCost) {
          const victim = owner[bestG];
          allocGainSum += (U[0][bestG] - U[0][p1Gift]) + (U[victim][p1Gift] - U[victim][bestG]);
          allocStealCount += 1;
          owner[bestG] = 0;
          owner[p1Gift] = victim;
          steals[bestG] += 1;
        }
      }

      const finalGift = new Int32Array(nPlayers);
      let gameSteals = 0;
      for (let g = 0; g < nPlayers; g++) {
        finalGift[owner[g]] = g;
        gameSteals += steals[g];
      }

      let gameU = 0;
      let envy = 0;
      for (let s = 0; s < nPlayers; s++) {
        const myVal = U[s][finalGift[s]];
        gameU += myVal;
        seatSum[s] += myVal;
        let rowMax = -Infinity;
        let rowMin = Infinity;
        for (let g = 0; g < nPlayers; g++) {
          if (U[s][g] > rowMax) rowMax = U[s][g];
          if (U[s][g] < rowMin) rowMin = U[s][g];
        }
        if (myVal >= rowMax - 1e-9) seatFav[s] += 1;
        if (myVal <= rowMin + 1e-9) seatWorst[s] += 1;
        if (rowMax > myVal + 1e-9) envy += 1;
      }

      let blocking = 0;
      const totalPairs = (nPlayers * (nPlayers - 1)) / 2;
      for (let i = 0; i < nPlayers; i++) {
        for (let j = i + 1; j < nPlayers; j++) {
          if (U[i][finalGift[j]] > U[i][finalGift[i]] + 1e-9 && U[j][finalGift[i]] > U[j][finalGift[j]] + 1e-9) {
            blocking += 1;
          }
        }
      }

      const meanU = gameU / nPlayers;
      sumMeanU += meanU;
      if (optMean > randMean + 1e-9) {
        sumSurplus += (meanU - randMean) / (optMean - randMean);
        validSurplusCount += 1;
      }
      sumSteals += gameSteals;
      sumEnvy += envy / nPlayers;
      sumSwap += blocking / totalPairs;
    }

    const seats = [];
    for (let s = 0; s < nPlayers; s++) {
      seats.push({
        seat: s + 1,
        meanU: seatSum[s] / nRuns,
        pctFav: (seatFav[s] / nRuns) * 100,
        pctWorst: (seatWorst[s] / nRuns) * 100,
      });
    }

    return {
      meanU: sumMeanU / nRuns,
      randMean: sumRandU / nRuns,
      optMean: sumOptU / nRuns,
      surplusPct: validSurplusCount > 0 ? (sumSurplus / validSurplusCount) * 100 : null,
      avgSteals: sumSteals / nRuns,
      envyPct: (sumEnvy / nRuns) * 100,
      swapPct: (sumSwap / nRuns) * 100,
      allocPerSteal: allocStealCount > 0 ? allocGainSum / allocStealCount : 0,
      seats,
    };
  }

  return { runBatch, hungarianMaxMean, shuffle, mulberry32 };
})();
