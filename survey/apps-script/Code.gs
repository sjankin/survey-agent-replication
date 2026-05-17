// ============================================================
// MAS-Misinfo Confirmatory Survey — Google Apps Script Backend
// Liao, Lim & Jankin (2026)
// ============================================================
// SECURITY: Keep this file private. Do NOT commit to a public repo.
// Deploy as: Execute as Me | Anyone can access (no sign-in required)

const CONFIG = {
  SECRET:       'YOUR_SHARED_SECRET',,   // must match SURVEY_SECRET in survey.js
  SHEET_NAME:   'responses',
  MIN_DURATION: 120,                    // minimum seconds to complete
  PID_REGEX:    /^[a-f0-9]{24}$/       // Prolific PID format
};

// Column headers (42 columns) — order must match survey.js HEADERS array
const HEADERS = [
  'prolific_pid', 'study_id', 'session_id', 'cell', 'condition', 'claim_order',
  'ts_arrived', 'ts_submitted', 'duration_sec',
  'q01_age', 'q02_gender', 'q03_education', 'q04_region', 'q05_income',
  'q06_lr', 'q07_party', 'q08_polint', 'q09_newsfreq', 'q10_newssrc',
  'q11_trust_gov', 'q12_trust_sci', 'q13_budgknow', 'q14_sceptic',
  'q15_attn1', 'q16_children', 'q17_num1', 'q18_num2',
  'cred_pre_a', 'share_pre_a', 'cred_post_a', 'share_post_a',
  'cred_pre_b', 'share_pre_b', 'cred_post_b', 'share_post_b',
  'cred_pre_c', 'share_pre_c', 'cred_post_c', 'share_post_c',
  'attn2', 'user_agent', 'screen_width'
];

// ============================================================
// doPost — main entry point
// ============================================================
function doPost(e) {
  // Acquire script lock (prevents concurrent duplicate writes)
  const lock = LockService.getScriptLock();
  try {
    lock.waitLock(10000);
  } catch (err) {
    return ok('lock_timeout');
  }

  try {
    // --- Parse JSON body ---
    let data;
    try {
      data = JSON.parse(e.postData.contents);
    } catch (parseErr) {
      return ok('parse_error');
    }

    // --- 1. Shared-secret authentication ---
    if (data.secret !== CONFIG.SECRET) {
      return ok('auth_error');
    }

    // --- 2. Prolific PID format check ---
    const pid = String(data.prolific_pid || '');
    if (!CONFIG.PID_REGEX.test(pid)) {
      // Allow TEST_ prefixed PIDs for local testing
      if (!pid.startsWith('TEST_')) {
        return ok('pid_error');
      }
    }

    // --- 3. Minimum completion time check ---
    const duration = Number(data.duration_sec);
    if (isNaN(duration) || duration < CONFIG.MIN_DURATION) {
      return ok('duration_error');
    }

    // --- 4. Deduplication check ---
    const ss  = SpreadsheetApp.getActiveSpreadsheet();
    const sheet = ss.getSheetByName(CONFIG.SHEET_NAME) || setupSheet(ss);
    const lastRow = sheet.getLastRow();
    if (lastRow > 1) {
      const existingPids = sheet.getRange(2, 1, lastRow - 1, 1).getValues().flat();
      if (existingPids.includes(pid)) {
        return ok('duplicate');
      }
    }

    // --- 5. Write row ---
    const row = HEADERS.map(col => {
      const val = data[col];
      return (val === undefined || val === null) ? '' : String(val);
    });
    sheet.appendRow(row);

    return ok('success');

  } catch (err) {
    return ok('server_error:' + err.message);
  } finally {
    lock.releaseLock();
  }
}

// ============================================================
// doGet — health check + secure data export
// Export: GET ?action=export&secret=CONFIG.SECRET
// ============================================================
function doGet(e) {
  const params = e && e.parameter ? e.parameter : {};
  if (params.action === 'export' && params.secret === CONFIG.SECRET) {
    const ss    = SpreadsheetApp.getActiveSpreadsheet();
    const sheet = ss.getSheetByName(CONFIG.SHEET_NAME);
    if (!sheet) {
      return ContentService
        .createTextOutput(JSON.stringify({error: 'sheet_not_found'}))
        .setMimeType(ContentService.MimeType.JSON);
    }
    const data    = sheet.getDataRange().getValues();
    const headers = data[0];
    const rows    = data.slice(1).map(row => {
      const obj = {};
      headers.forEach((h, i) => { obj[h] = row[i]; });
      return obj;
    });
    return ContentService
      .createTextOutput(JSON.stringify({n: rows.length, rows: rows}))
      .setMimeType(ContentService.MimeType.JSON);
  }
  return ContentService
    .createTextOutput('MAS-Misinfo survey endpoint is active.')
    .setMimeType(ContentService.MimeType.TEXT);
}

// ============================================================
// setupSheet — initialise header row on first run
// ============================================================
function setupSheet(ss) {
  const sheet = ss.insertSheet(CONFIG.SHEET_NAME);
  sheet.appendRow(HEADERS);
  sheet.setFrozenRows(1);
  sheet.getRange(1, 1, 1, HEADERS.length)
       .setFontWeight('bold')
       .setBackground('#4a90d9')
       .setFontColor('#ffffff');
  // Freeze prolific_pid column for easy scrolling
  sheet.setFrozenColumns(1);
  return sheet;
}

// ============================================================
// ok — always return HTTP 200 with JSON status
// (no-cors POSTs cannot read the body, but the server still writes)
// ============================================================
function ok(status) {
  return ContentService
    .createTextOutput(JSON.stringify({ status: status, ts: new Date().toISOString() }))
    .setMimeType(ContentService.MimeType.JSON);
}

// ============================================================
// manualSetup — run once in the Apps Script editor to create the sheet
// ============================================================
function manualSetup() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  const existing = ss.getSheetByName(CONFIG.SHEET_NAME);
  if (existing) {
    Logger.log('Sheet "' + CONFIG.SHEET_NAME + '" already exists — no action taken.');
  } else {
    setupSheet(ss);
    Logger.log('Sheet "' + CONFIG.SHEET_NAME + '" created with ' + HEADERS.length + ' columns.');
  }
}
