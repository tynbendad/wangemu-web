#!/usr/bin/env node
// Automated end-to-end verification suite for STARGAZE on the Wang 2200T WASM emulator.
// Loads STARGAZE from AI.wvd, executes 10 test cases (Alt/Az, True/Auto-Mag/Custom-Mag,
// Equinox/Solstice, Info Guide, ASCII Constellation Charts, and RAM bounds).

const fs = require('fs');
const path = require('path');
const assert = require('assert');

const repoRoot = path.resolve(__dirname, '..');
const distDir = path.join(repoRoot, 'dist');
const wvdPath = fs.existsSync(path.join(distDir, 'disks', 'AI.wvd'))
    ? path.join(distDir, 'disks', 'AI.wvd')
    : path.join(repoRoot, 'disks', 'AI.wvd');

if (!fs.existsSync(path.join(distDir, 'wangemu.js'))) {
    console.error('ERROR: dist/wangemu.js not found. Build web/dist first.');
    process.exit(1);
}

let lastScreen = '';
let frameCount = 0;
let frameWaiters = [];

global.requestAnimationFrame = (cb) => setImmediate(() => cb(Date.now()));

global.renderCRT = function(cols, rows, curs_x, curs_y, displayPtr) {
    frameCount++;
    const mem = global.Module.HEAPU8;
    const lines = [];
    for (let y = 0; y < rows; y++) {
        let rowStr = '';
        for (let x = 0; x < cols; x++) {
            const c = mem[displayPtr + y * cols + x] & 0x7F;
            rowStr += (c >= 32 && c < 127) ? String.fromCharCode(c) : ' ';
        }
        lines.push(rowStr.replace(/\s+$/, ''));
    }
    lastScreen = lines.join('\n');
    const pending = frameWaiters;
    frameWaiters = [];
    for (const w of pending) {
        if (frameCount >= w.target) w.resolve();
        else frameWaiters.push(w);
    }
};

global.Module = { locateFile: (p) => path.join(distDir, p) };
const Mod = require(path.join(distDir, 'wangemu.js'));
global.Module = Mod;

function waitFrames(n) {
    return new Promise((resolve) => frameWaiters.push({ target: frameCount + n, resolve }));
}

async function sendLine(str) {
    for (const ch of str) {
        Mod._send_keystroke(ch.charCodeAt(0));
        await waitFrames(1);
    }
    Mod._send_keystroke(13);
    await waitFrames(2);
}

async function waitFor(substr, maxFrames = 600) {
    for (let i = 0; i < maxFrames; i++) {
        if (lastScreen.includes(substr)) return lastScreen;
        await waitFrames(2);
    }
    throw new Error(`Timed out waiting for "${substr}". Last CRT:\n${lastScreen}`);
}

function assertNoError(label) {
    assert(!lastScreen.includes('^ERR'), `${label}: unexpected Wang BASIC error:\n${lastScreen}`);
    const lines = lastScreen.split('\n');
    assert(lines.length <= 16, `${label}: exceeded 16 CRT rows (${lines.length})`);
    for (const l of lines) {
        assert(l.length <= 64, `${label}: line exceeded 64 cols: "${l}"`);
    }
}

function assertScreenContains(label, expectedSnippets) {
    assertNoError(label);
    for (const s of expectedSnippets) {
        assert(
            lastScreen.includes(s),
            `${label}: expected CRT to contain "${s}", got:\n${lastScreen}`
        );
    }
    console.log(`  PASS: ${label}`);
}

async function main() {
    console.log(`Running STARGAZE automated tests against ${path.relative(repoRoot, wvdPath)}...`);
    while (frameCount < 5) await new Promise(r => setTimeout(r, 20));
    Mod._set_turbo(1);
    await waitFrames(5);

    // Measure empty RAM baseline
    await sendLine('10 END');
    await sendLine('RUN');
    await waitFor('FREE SPACE=');
    const baseFree = parseInt(lastScreen.match(/FREE SPACE=(\d+)/)[1], 10);
    await sendLine('CLEAR');
    await waitFrames(5);

    // Mount AI.wvd and load STARGAZE
    Mod.FS.writeFile('/AI.wvd', fs.readFileSync(wvdPath));
    const mounted = Mod.ccall('mount_disk', 'number', ['number', 'string'], [0, '/AI.wvd']);
    assert.strictEqual(mounted, 1, 'Failed to mount AI.wvd');
    await waitFrames(5);

    await sendLine('LOAD DC F "STARGAZE"');
    await waitFrames(30);
    assertNoError('LOAD DC F "STARGAZE"');
    console.log('  PASS: Loaded STARGAZE from AI.wvd');

    await sendLine('RUN');
    await waitFor('SELECT CITY (0-10)');
    assertScreenContains('Startup major cities picker (no default)', [
        '1. NEW YORK',
        '3. DENVER',
        '6. LONDON',
        '9. SYDNEY',
        '0. ENTER CUSTOM LAT / LON / UTC'
    ]);
    await sendLine('0');
    await waitFor('LATITUDE');
    await sendLine('40.5853');
    await waitFor('LONGITUDE');
    await sendLine('-105.0844');
    await waitFor('UTC OFFSET');
    await sendLine('-7');
    await waitFor('SELECT (1-8)');
    assertScreenContains('Main Menu (custom 40.5853, -105.0844)', ['40.5853', '-105.0844', '-7.0', '0.0']);

    // Test 1: Info & Accuracy Guide
    await sendLine('7');
    await waitFor('PRESS RETURN');
    assertScreenContains('Test 1: Info & Accuracy Guide', [
        'STARGAZE GUIDE & ACCURACY',
        '1 DEC (+-5KM)',
        '1900-2100',
        'WMM-2025'
    ]);
    await sendLine('');
    await waitFor('SELECT (1-8)');

    // Test 2: Geminids 2026-12-13 (Fort Collins, True North)
    await sendLine('2');
    await waitFor('SELECT NUMBER');
    await sendLine('6');
    await waitFor('YEAR');
    await sendLine('2026');
    await waitFor('MONTH');
    await sendLine('12');
    await waitFor('DAY');
    await sendLine('13');
    await waitFor('PRESS RETURN');
    assertScreenContains('Test 2: Geminids 2026-12-13 Fort Collins (True)', [
        'GEMINIDS (DEC 13-14) DEC 13, 2026  MOON 26% WAX',
        'AZM(TRU)',
        '18:00     2.1      46.7    NE',
        '01:00    76.1     118.7    SE',
        '02:00    82.3     183.0    S    * PEAK TRANSIT *',
        '06:00    41.8     281.2    W'
    ]);

    // Test 3: Orion ASCII Chart + Schedule 2026-01-15 (Fort Collins, True North)
    await sendLine('');
    await waitFor('SELECT (1-8)');
    await sendLine('1');
    await waitFor('SELECT NUMBER');
    await sendLine('1');
    await waitFor('KEEP DATE');
    assertScreenContains('Test 3a: Orion ASCII Constellation Chart', [
        '*@*',
        'HOURGLASS + 3-STAR BELT'
    ]);
    await sendLine('N');
    await waitFor('YEAR');
    await sendLine('2026');
    await waitFor('MONTH');
    await sendLine('1');
    await waitFor('DAY');
    await sendLine('15');
    await waitFor('PRESS RETURN');
    assertScreenContains('Test 3b: Orion 2026-01-15 Fort Collins (True)', [
        'ORION (ALNILAM) JAN 15, 2026  MOON 5% WAN',
        '18:00    22.2     112.3    E',
        '22:00    48.2     181.9    S    * PEAK TRANSIT *',
        '04:00    -1.9     270.1    W    BELOW HORIZON',
        '06:00   -24.3     290.9    W    BELOW HORIZON'
    ]);

    // Test 4: Andromeda M31 2026-01-15 (keep date)
    await sendLine('');
    await waitFor('SELECT (1-8)');
    await sendLine('3');
    await waitFor('SELECT NUMBER');
    await sendLine('2');
    await waitFor('KEEP DATE');
    await sendLine('Y');
    await waitFor('PRESS RETURN');
    assertScreenContains('Test 4: Andromeda M31 2026-01-15 Fort Collins', [
        'ANDROMEDA M31 (GALAXY) JAN 15, 2026  MOON 5% WAN',
        '18:00    79.1     279.1    W    * PEAK TRANSIT *',
        '03:00    -3.5     337.8    N    BELOW HORIZON'
    ]);

    // Test 5: Equinox & Solstice 2026 (UTC -7)
    await sendLine('');
    await waitFor('SELECT (1-8)');
    await sendLine('5');
    await waitFor('YEAR (1000');
    await sendLine('2026');
    await waitFor('PRESS RETURN');
    assertScreenContains('Test 5: Equinox & Solstice 2026 (UTC & Local)', [
        'SEASONAL SOLAR EVENTS FOR YEAR 2026',
        'MAR EQUINOX    MAR 20, 2026  14:41    MAR 20 07:41',
        'JUN SOLSTICE   JUN 21, 2026  08:24    JUN 21 01:24',
        'SEP EQUINOX    SEP 23, 2026  00:14    SEP 22 17:14',
        'DEC SOLSTICE   DEC 21, 2026  20:54    DEC 21 13:54'
    ]);

    // Test 6: Auto Magnetic Declination (WMM-2025 deg-3 -> +8.6 for Fort Collins) + Custom +7.5
    await sendLine('');
    await waitFor('SELECT (1-8)');
    await sendLine('6');
    await waitFor('SELECT (0-3)');
    await sendLine('3');
    await waitFor('SELECT (1-3)');
    assertScreenContains('Test 6a: WMM-2025 Auto Magnetic Est (Fort Collins)', [
        'AUTO MAGNETIC EST',
        '8.6 DEG'
    ]);
    await sendLine('2');
    await waitFor('SELECT (0-3)');
    assertScreenContains('Test 6b: Settings shows AUTO-MAG', ['8.6 DEG (AUTO-MAG)']);
    // Switch to custom 7.5 for exact bearing check
    await sendLine('3');
    await waitFor('SELECT (1-3)');
    await sendLine('3');
    await waitFor('DECLINATION ANGLE');
    await sendLine('7.5');
    await waitFor('SELECT (0-3)');
    await sendLine('0');
    await waitFor('SELECT (1-8)');
    await sendLine('2');
    await waitFor('SELECT NUMBER');
    await sendLine('6');
    await waitFor('KEEP DATE');
    await sendLine('N');
    await waitFor('YEAR');
    await sendLine('2026');
    await waitFor('MONTH');
    await sendLine('12');
    await waitFor('DAY');
    await sendLine('13');
    await waitFor('PRESS RETURN');
    assertScreenContains('Test 6c: Geminids Fort Collins Magnetic (+7.5)', [
        'AZM(MAG)',
        '01:00    76.1     111.2    E',
        '02:00    82.3     175.5    S    * PEAK TRANSIT *'
    ]);

    // Test 7: Custom Polaris (RA 2.53, Dec 89.26) wrap-around at MAG +7.5
    await sendLine('');
    await waitFor('SELECT (1-8)');
    await sendLine('4');
    await waitFor('TARGET NAME');
    await sendLine('POLARIS');
    await waitFor('RA (0-24');
    await sendLine('2.53');
    await waitFor('DEC (-90');
    await sendLine('89.26');
    await waitFor('KEEP DATE');
    await sendLine('Y');
    await waitFor('PRESS RETURN');
    assertScreenContains('Test 7: Custom Polaris wrap-around (MAG +7.5)', [
        'POLARIS (CUSTOM) DEC 13, 2026  MOON 26% WAX',
        '21:00    41.3     352.5    N    * PEAK TRANSIT *'
    ]);

    // Test 8: Pick Sydney (#9) from major cities list with AUTO-MAG -> auto-sets -33.87, 151.21, UTC+10, MAG+12.9!
    await sendLine('');
    await waitFor('SELECT (1-8)');
    await sendLine('6');
    await waitFor('SELECT (0-3)');
    await sendLine('3');
    await waitFor('SELECT (1-3)');
    await sendLine('2'); // enable AUTO-MAG first, then pick Sydney from city menu!
    await waitFor('SELECT (0-3)');
    await sendLine('1');
    await waitFor('SELECT CITY (0-10)');
    await sendLine('9');
    await waitFor('SELECT (0-3)');
    assertScreenContains('Test 8a: Sydney city preset + Auto-Mag (+12.9)', [
        '-33.8700,  151.2100',
        '10.0',
        '12.9 DEG (AUTO-MAG)'
    ]);
    await sendLine('0');
    await waitFor('SELECT (1-8)');
    await sendLine('1');
    await waitFor('SELECT NUMBER');
    await sendLine('4');
    await waitFor('KEEP DATE');
    assertScreenContains('Test 8b: Scorpius ASCII Chart', ['CURVED FISHHOOK']);
    await sendLine('N');
    await waitFor('YEAR');
    await sendLine('2026');
    await waitFor('MONTH');
    await sendLine('7');
    await waitFor('DAY');
    await sendLine('15');
    await waitFor('PRESS RETURN');
    assertScreenContains('Test 8c: Scorpius 2026-07-15 Sydney (Auto-Mag +12.9)', [
        'SCORPIUS (ANTARES) JUL 15, 2026  MOON 1% NEW',
        'AZM(MAG)',
        '21:00    82.5     335.0    NW   * PEAK TRANSIT *',
        '05:00    -8.4     217.1    SW   BELOW HORIZON'
    ]);

    // Test 9: Cassiopeia from Sydney (ASCII chart + always below horizon -> no peak transit)
    await sendLine('');
    await waitFor('SELECT (1-8)');
    await sendLine('1');
    await waitFor('SELECT NUMBER');
    await sendLine('3');
    await waitFor('KEEP DATE');
    assertScreenContains('Test 9a: Cassiopeia ASCII Chart', ['SHARP W (OR M) SHAPE']);
    await sendLine('Y');
    await waitFor('PRESS RETURN');
    assertNoError('Test 9b: Cassiopeia Sydney (never rises)');
    const belowCount = (lastScreen.match(/BELOW HORIZON/g) || []).length;
    assert.strictEqual(belowCount, 13, `Expected 13 BELOW HORIZON rows, got ${belowCount}`);
    assert(!lastScreen.includes('PEAK TRANSIT'), 'Never-rising object must not mark PEAK TRANSIT');
    console.log('  PASS: Test 9b: Cassiopeia Sydney (13/13 BELOW HORIZON, no false peak)');

    // Quit & verify RAM footprint
    await sendLine('');
    await waitFor('SELECT (1-8)');
    await sendLine('8');
    await waitFor('FREE SPACE=');
    const endFree = parseInt(lastScreen.match(/FREE SPACE=(\d+)/)[1], 10);
    const usedBytes = baseFree - endFree;
    console.log(`  INFO: Total RAM used = ${usedBytes} bytes (baseline ${baseFree} -> ${endFree})`);
    assert(usedBytes <= 12288, `RAM usage ${usedBytes} bytes exceeded 12KB limit!`);
    console.log('  PASS: Compact RAM footprint verified');

    console.log('ALL STARGAZE TESTS PASSED!');
    process.exit(0);
}

main().catch((err) => {
    console.error('TEST FAILURE:', err.message || err);
    process.exit(1);
});
