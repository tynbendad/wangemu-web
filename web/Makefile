CXX = em++
CC = emcc
SRC_DIR = ../src
BUILD_DIR = build
DIST_DIR = ../dist

CXXFLAGS = -O2 -std=c++17 -I$(SRC_DIR) -I./wx_shim
CFLAGS = -O2 -I$(SRC_DIR)

ALL_CPP = $(filter-out $(SRC_DIR)/Ui%.cpp, $(wildcard $(SRC_DIR)/*.cpp))
OBJS = $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(ALL_CPP)) \
       $(BUILD_DIR)/UiCrt_Charset.o \
       $(BUILD_DIR)/i8080.o

EXPORTS = '["_main","_send_keystroke","_mount_disk","_flush_disk","_eject_disk","_trigger_reset","_set_speed_mode","_set_turbo","_get_chargen_ptr"]'

.PHONY: all dist test serve clean

all: $(BUILD_DIR)/wangemu.js

$(BUILD_DIR)/wangemu.js: $(OBJS) web_main.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(OBJS) web_main.cpp -o $(BUILD_DIR)/wangemu.js \
	  -sEXPORTED_FUNCTIONS=$(EXPORTS) \
	  -sEXPORTED_RUNTIME_METHODS='["ccall","cwrap","FS","HEAPU8"]' \
	  -sALLOW_MEMORY_GROWTH=1

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/i8080.o: $(SRC_DIR)/i8080.c
	@mkdir -p $(BUILD_DIR)
	$(CC) $(CFLAGS) -c $< -o $@

dist: $(BUILD_DIR)/wangemu.js
	rm -rf $(DIST_DIR)
	mkdir -p $(DIST_DIR)/disks
	cp index.html $(BUILD_DIR)/wangemu.js $(BUILD_DIR)/wangemu.wasm ../LICENSE $(DIST_DIR)/
	cp ../disks/*.wvd $(DIST_DIR)/disks/ 2>/dev/null || true
	python3 -c 'import glob, json, os; files = sorted(os.path.basename(p) for p in glob.glob("../disks/*.wvd")); open("$(DIST_DIR)/disks/manifest.json", "w").write(json.dumps(files, indent=2))'
	$(MAKE) test

test:
	python3 ../wvdutil/wvdutil.py $(DIST_DIR)/disks/AI.wvd check
	node ../tests/test_stargaze.js

serve: dist
	python3 -m http.server 8080 --directory $(DIST_DIR)

clean:
	rm -rf $(BUILD_DIR) $(DIST_DIR)
