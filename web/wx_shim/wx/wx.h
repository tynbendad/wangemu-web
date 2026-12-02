#pragma once
#include <string>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cassert>

#define wxT(x) x
#define _(x) x
#define wxASSERT(x) assert(x)
#define wxCHECK(cond, rc) do { if (!(cond)) return rc; } while (0)
#define wxCHECK_RET(cond, msg) do { if (!(cond)) return; } while (0)
#define wxLogDebug(...) ((void)0)
#define wxLogMessage(...) ((void)0)
#define wxLogWarning(...) ((void)0)
#define wxLogError(...) fprintf(stderr, __VA_ARGS__)

#define wxPATH_GET_VOLUME 1
#define wxCONFIG_USE_LOCAL_FILE 1
#define wxFD_OPEN 1
#define wxFD_FILE_MUST_EXIST 2
#define wxFD_SAVE 4
#define wxFD_OVERWRITE_PROMPT 8
#define wxID_OK 1
#define wxID_CANCEL 0
#define wxEmptyString ""

enum {
    wxVERTICAL = 0,
    wxHORIZONTAL = 1,
    wxALL = 1,
    wxSYS_SCREEN_X = 0,
    wxSYS_SCREEN_Y = 1,
    wxEVT_LEFT_DOWN = 1,
    wxEVT_MIDDLE_DOWN = 2,
    wxEVT_RIGHT_DOWN = 3,
    wxFONTFAMILY_MODERN = 0,
    wxFONTSTYLE_NORMAL = 0,
    wxFONTWEIGHT_BOLD = 0,
    wxALIGN_TOP = 0,
    wxDEFAULT_DIALOG_STYLE = 0,
    wxRESIZE_BORDER = 0
};

#define WXUNUSED(x) x

struct wxPoint {
    int x = 0, y = 0;
    wxPoint(int xx = 0, int yy = 0) : x(xx), y(yy) {}
};

struct wxSize {
    int w = 0, h = 0;
    wxSize(int ww = 0, int hh = 0) : w(ww), h(hh) {}
};

#define wxDefaultPosition wxPoint()
#define wxDefaultSize wxSize()

struct wxRect {
    int x = 0, y = 0, width = 0, height = 0;
    wxRect(int xx = 0, int yy = 0, int ww = 0, int hh = 0) : x(xx), y(yy), width(ww), height(hh) {}
    int GetBottom() const { return y + height; }
    int GetRight() const { return x + width; }
    int GetX() const { return x; }
    int GetY() const { return y; }
    int GetWidth() const { return width; }
    int GetHeight() const { return height; }
    void Offset(int dx, int dy) { x += dx; y += dy; }
};

class wxString : public std::string {
public:
    using std::string::string;
    wxString() = default;
    wxString(const char* s) : std::string(s ? s : "") {}
    wxString(const std::string& s) : std::string(s) {}
    wxString operator+(const char* s) const { return wxString(std::string(*this) + (s ? s : "")); }
    wxString operator+(const wxString& s) const { return wxString(std::string(*this) + s); }
    const char* c_str() const noexcept { return std::string::c_str(); }
    const char* mb_str() const noexcept { return std::string::c_str(); }
    bool IsEmpty() const noexcept { return empty(); }
    size_t Len() const noexcept { return size(); }
    bool IsNumber() const {
        if (empty()) return false;
        size_t start = 0;
        if (at(0) == '-' || at(0) == '+') start = 1;
        if (start == size()) return false;
        for (size_t i = start; i < size(); ++i) {
            if (!std::isdigit(at(i))) return false;
        }
        return true;
    }
    bool ToLong(long* val, int base = 10) const {
        if (!val) return false;
        char* end = nullptr;
        *val = std::strtol(c_str(), &end, base);
        return end != c_str();
    }
    template<typename... Args>
    void Printf(const char* fmt, Args&&... args) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf), fmt, std::forward<Args>(args)...);
        assign(buf);
    }
    static wxString Format(const char* fmt, ...) { return wxString(); }
};

class wxArrayString : public std::vector<wxString> {
public:
    using std::vector<wxString>::vector;
};

class wxColor {
public:
    wxColor(const char*) {}
    wxColor(unsigned char, unsigned char, unsigned char) {}
};

class wxFont {
public:
    wxFont(int = 10, int = 0, int = 0, int = 0, bool = false, const wxString& = "", int = 0) {}
};

class wxSizer {
public:
    virtual ~wxSizer() = default;
    template<typename... Args>
    void Add(Args&&...) {}
    void SetSizeHints(class wxWindow*) {}
};

class wxBoxSizer : public wxSizer {
public:
    wxBoxSizer(int orient) {}
};

class wxFlexGridSizer : public wxSizer {
public:
    wxFlexGridSizer(int, int, int, int) {}
};

class wxObject {
public:
    virtual ~wxObject() = default;
};

class wxWindow : public wxObject {
public:
    wxWindow() = default;
    wxWindow(wxWindow*, int, const std::string&, const wxPoint& = wxPoint(), const wxSize& = wxSize(), long = 0) {}
    void SetBackgroundColour(const wxColor&) {}
    void SetFont(const wxFont&) {}
    void SetAutoLayout(bool) {}
    wxRect GetRect() const { return wxRect{}; }
    void SetSizer(wxSizer*) {}
    void Layout() {}
    void Move(const wxPoint&) {}
    void Move(int, int) {}
    void GetPosition(int* x, int* y) const { if(x)*x=0; if(y)*y=0; }
    void GetSize(int* w, int* h) const { if(w)*w=800; if(h)*h=600; }
    void GetClientSize(int* w, int* h) const { if(w)*w=800; if(h)*h=600; }
    void SetSize(const wxSize&) {}
    void SetSize(int, int, int, int) {}
    void SetClientSize(const wxSize&) {}
    template<typename... Args>
    void Bind(Args&&...) {}
};

class wxPanel : public wxWindow {};
class wxFrame : public wxWindow {};
class wxDialog : public wxWindow {
public:
    wxDialog() = default;
    wxDialog(wxWindow*, int, const std::string&, const wxPoint& = wxPoint(), const wxSize& = wxSize(), long = 0) {}
    void EndModal(int) {}
};

class wxDC {};
class wxEvent {};
class wxCommandEvent : public wxEvent {};
class wxMouseEvent : public wxEvent {};
class wxPaintEvent : public wxEvent {};
class wxSizeEvent : public wxEvent {};
class wxEraseEvent : public wxEvent {};
class wxTimerEvent : public wxEvent {};
class wxKeyEvent : public wxEvent {};
class wxIdleEvent : public wxEvent {};

class wxTimer {};
class wxCmdLineParser {};
class wxMenu {};

class wxSystemSettings {
public:
    static int GetMetric(int) { return 800; }
};

class wxStaticText : public wxWindow {
public:
    wxStaticText(wxWindow*, int, const std::string&, const wxPoint& = wxPoint(), const wxSize& = wxSize(), long = 0) {}
};

class wxApp {
public:
    virtual bool OnInit() { return true; }
    virtual int OnExit() { return 0; }
    virtual void OnInitCmdLine(wxCmdLineParser&) {}
    virtual bool OnCmdLineParsed(wxCmdLineParser&) { return true; }
};

class wxFileConfig {
public:
    wxFileConfig(const wxString& = "", const wxString& = "", const wxString& = "", const wxString& = "", long = 0) {}
    void SetPath(const wxString&) {}
    bool Read(const wxString&, wxString*) { return false; }
    bool Write(const wxString&, const wxString&) { return true; }
};

class wxConfigBase {
public:
    static wxConfigBase* Set(wxConfigBase* p) { return p; }
};

class wxFileName {
public:
    wxFileName(const wxString& = "") {}
    bool IsAbsolute() const { return true; }
    void MakeAbsolute() {}
    wxString GetFullPath() const { return "wangemu.ini"; }
    int GetDirCount() const { return 0; }
    wxArrayString GetDirs() const { return wxArrayString(); }
    void AppendDir(const wxString&) {}
    void Normalize() {}
    wxString GetPath(int = 0) const { return "."; }
};

class wxStandardPathsBase {
public:
    wxString GetExecutablePath() const { return "wangemu"; }
    wxString GetResourcesDir() const { return "."; }
    wxString GetUserConfigDir() const { return "."; }
};

class wxStandardPaths {
public:
    static const wxStandardPathsBase& Get() {
        static wxStandardPathsBase p;
        return p;
    }
};

class wxStringTokenizer {
    std::vector<std::string> tokens;
    size_t idx = 0;
public:
    wxStringTokenizer(const wxString& str, const wxString& delim = " \t\r\n") {
        size_t start = 0, end = 0;
        while ((end = str.find_first_of(delim, start)) != std::string::npos) {
            tokens.push_back(str.substr(start, end - start));
            start = end + 1;
        }
        tokens.push_back(str.substr(start));
    }
    size_t CountTokens() const { return tokens.size() - idx; }
    bool HasMoreTokens() const { return idx < tokens.size(); }
    wxString GetNextToken() {
        if (idx < tokens.size()) return tokens[idx++];
        return "";
    }
};

class wxLongLong {
    int64_t val = 0;
public:
    wxLongLong(int64_t v = 0) : val(v) {}
    uint32_t GetLo() const { return (uint32_t)(val & 0xFFFFFFFF); }
    int32_t GetHi() const { return (int32_t)(val >> 32); }
};

class wxStopWatch {
public:
    void Start(long = 0) {}
    wxLongLong TimeInMicro() const { return wxLongLong(1000); }
};

inline void wxMilliSleep(unsigned long) {}

class wxFileDialog {
public:
    wxFileDialog(wxWindow*, const wxString& = "", const wxString& = "", const wxString& = "", const wxString& = "", long = 0) {}
    void SetFilterIndex(int) {}
    int GetFilterIndex() const { return 0; }
    int ShowModal() { return wxID_CANCEL; }
    wxString GetDirectory() const { return ""; }
    wxString GetFilename() const { return ""; }
    wxString GetPath() const { return ""; }
};

typedef int wxWindowID;
