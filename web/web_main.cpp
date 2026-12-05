#include <emscripten.h>
#include <emscripten/html5.h>
#include <cstdio>
#include <cstdarg>
#include <memory>
#include "system2200.h"
#include "Terminal.h"
#include "Ui.h"
#include "UiCrt_Charset.h"
#include "SysCfgState.h"
#include "IoCardDisk.h"

// Forward declarations / stubs for UI classes required by Ui.h
class CrtFrame {};
class PrinterFrame {};

// Terminal tracking state for browser integration
struct TermInfo {
    int io_addr;
    int term_num;
    int screen_type;
    crt_state_t *crt_state;
};

static TermInfo g_term = {0, 0, 0, nullptr};
static int g_speed_mode = 0; // 0 = 1x Realtime, 1 = 2x Speed, 2 = Turbo

// ---- UI Interface Implementations ----

std::shared_ptr<CrtFrame> UI_displayInit(int screen_type, int io_addr, int term_num, crt_state_t *crt_state) {
    g_term.screen_type = screen_type;
    g_term.io_addr = io_addr;
    g_term.term_num = term_num;
    g_term.crt_state = crt_state;
    return std::make_shared<CrtFrame>();
}

void UI_displayDestroy(CrtFrame *wnd) {
    g_term.crt_state = nullptr;
}

void UI_displayDing(CrtFrame *wnd) {
    EM_ASM({
        if (typeof playBeep === 'function') {
            playBeep();
        }
    });
}

void UI_setSimSeconds(unsigned long seconds, float relative_speed) {}

void UI_diskEvent(int slot, int drive) {}

std::shared_ptr<PrinterFrame> UI_printerInit(int io_addr) {
    return std::make_shared<PrinterFrame>();
}

void UI_printerDestroy(PrinterFrame *wnd) {}

void UI_printerChar(PrinterFrame *wnd, uint8 byte) {}

void UI_systemConfigDlg() {}

void UI_configureCard(IoCard::card_t card_type, CardCfgState *cfg) {}

void UI_error(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
}

void UI_warn(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vfprintf(stderr, fmt, args);
    va_end(args);
}

void UI_info(const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vfprintf(stdout, fmt, args);
    va_end(args);
}

bool UI_confirm(const char *fmt, ...) {
    return true;
}

// ---- Emscripten Main Loop & Keyboard Forwarding ----

static void main_loop() {
    int effective_ms = 16;
    if (g_speed_mode == 1) {
        effective_ms = 32;
    } else if (g_speed_mode >= 2) {
        effective_ms = 200;
    }
    system2200::emulateTimeslice(effective_ms);

    // Render CRT buffer onto HTML5 canvas via JS helper
    if (g_term.crt_state) {
        int cols = g_term.crt_state->chars_w;
        int rows = (g_term.screen_type == UI_SCREEN_64x16) ? 16 : 24;
        int curs_x = g_term.crt_state->curs_x;
        int curs_y = g_term.crt_state->curs_y;

        EM_ASM_({
            var cols = $0;
            var rows = $1;
            var curs_x = $2;
            var curs_y = $3;
            var displayPtr = $4;
            if (typeof renderCRT === 'function') {
                renderCRT(cols, rows, curs_x, curs_y, displayPtr);
            }
        }, cols, rows, curs_x, curs_y, (uintptr_t)g_term.crt_state->display);
    }
}

extern "C" {
    EMSCRIPTEN_KEEPALIVE
    const uint8* get_chargen_ptr() {
        return chargen;
    }

    EMSCRIPTEN_KEEPALIVE
    void set_speed_mode(int mode) {
        g_speed_mode = mode;
        bool realtime = (g_speed_mode == 0);
        system2200::regulateCpuSpeed(realtime);
        system2200::setDiskRealtime(realtime);
    }

    EMSCRIPTEN_KEEPALIVE
    void set_turbo(int enabled) {
        set_speed_mode(enabled ? 2 : 0);
    }

    EMSCRIPTEN_KEEPALIVE
    void trigger_reset(int hard_reset) {
        system2200::reset(hard_reset != 0);
    }

    EMSCRIPTEN_KEEPALIVE
    void send_keystroke(int keycode) {
        system2200::dispatchKeystroke(0x01, g_term.term_num, keycode);
    }

    EMSCRIPTEN_KEEPALIVE
    int mount_disk(int drive, const char* filename) {
        int slot = -1;
        if (!system2200::findDiskController(0, &slot)) {
            return 0;
        }
        if (IoCardDisk::wvdDriveStatus(slot, drive) & IoCardDisk::WVD_STAT_DRIVE_OCCUPIED) {
            IoCardDisk::wvdFlush(slot, drive);
            IoCardDisk::wvdRemoveDisk(slot, drive);
        }
        return IoCardDisk::wvdInsertDisk(slot, drive, filename) ? 1 : 0;
    }

    EMSCRIPTEN_KEEPALIVE
    void flush_disk(int drive) {
        int slot = -1;
        if (system2200::findDiskController(0, &slot) &&
            (IoCardDisk::wvdDriveStatus(slot, drive) & IoCardDisk::WVD_STAT_DRIVE_OCCUPIED)) {
            IoCardDisk::wvdFlush(slot, drive);
        }
    }

    EMSCRIPTEN_KEEPALIVE
    void eject_disk(int drive) {
        int slot = -1;
        if (system2200::findDiskController(0, &slot) &&
            (IoCardDisk::wvdDriveStatus(slot, drive) & IoCardDisk::WVD_STAT_DRIVE_OCCUPIED)) {
            IoCardDisk::wvdFlush(slot, drive);
            IoCardDisk::wvdRemoveDisk(slot, drive);
        }
    }
}

int main() {
    // Initialize system2200
    system2200::initialize();

    SysCfgState cfg;
    cfg.setDefaults();
    cfg.setCpuType(Cpu2200::CPUTYPE_2200T);  // Built-in BASIC in ROM!
    system2200::setConfig(cfg);

    // Cold reset to boot emulator
    system2200::reset(true);

    // Run emulator on emscripten main loop (0 = requestAnimationFrame, true = simulate infinite loop)
    emscripten_set_main_loop(main_loop, 0, true);

    return 0;
}
