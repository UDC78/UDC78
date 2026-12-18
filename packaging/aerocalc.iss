; Установщик AeroCalc (Inno Setup 6). Сборка: iscc /DMyAppVersion=2.2.0 packaging\aerocalc.iss
; Ожидает собранную программу в dist\AeroCalc (pyinstaller packaging\aerocalc.spec).
#ifndef MyAppVersion
  #define MyAppVersion "0.0.0"
#endif
#define MyAppName "AeroCalc"
#define MyAppExe "AeroCalc.exe"
#define Root ".."

[Setup]
AppId={{6E0C6B2E-6A3B-4C55-9E0A-AE0CA1C00178}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher=AeroCalc
VersionInfoVersion={#MyAppVersion}
VersionInfoDescription=AeroCalc — расчёт характеристик самолёта
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
PrivilegesRequiredOverridesAllowed=dialog
OutputDir={#Root}\dist
OutputBaseFilename=AeroCalc-{#MyAppVersion}-setup
SetupIconFile={#Root}\packaging\aerocalc.ico
UninstallDisplayIcon={app}\{#MyAppExe}
WizardStyle=modern
WizardImageFile={#Root}\packaging\wizard_side.bmp
WizardSmallImageFile={#Root}\packaging\wizard_small.bmp
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
ChangesAssociations=yes

[Languages]
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "uk"; MessagesFile: "compiler:Languages\Ukrainian.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "assoc"; Description: "Открывать файлы самолётов .aerocalc в AeroCalc"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#Root}\dist\AeroCalc\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#Root}\README.md"; DestDir: "{app}"; Flags: ignoreversion
#ifexist "..\dist\MicrosoftEdgeWebview2Setup.exe"
Source: "{#Root}\dist\MicrosoftEdgeWebview2Setup.exe"; DestDir: "{tmp}"; Flags: deleteafterinstall; Check: NeedsWebView2
#endif

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"
Name: "{group}\AeroCalc — в браузере"; Filename: "{app}\{#MyAppExe}"; Parameters: "--browser"
Name: "{group}\AeroCalc — командная строка"; Filename: "{cmd}"; Parameters: "/k ""{app}\aerocalc-cli.exe"" --help"; WorkingDir: "{userdocs}"
Name: "{group}\Руководство (README)"; Filename: "{app}\README.md"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExe}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.aerocalc"; ValueType: string; ValueName: ""; ValueData: "AeroCalc.Aircraft"; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\AeroCalc.Aircraft"; ValueType: string; ValueName: ""; ValueData: "Самолёт AeroCalc"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\AeroCalc.Aircraft\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: "{app}\{#MyAppExe},0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\AeroCalc.Aircraft\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\{#MyAppExe}"" --open ""%1"""; Tasks: assoc

[Run]
#ifexist "..\dist\MicrosoftEdgeWebview2Setup.exe"
Filename: "{tmp}\MicrosoftEdgeWebview2Setup.exe"; Parameters: "/silent /install"; StatusMsg: "Установка Microsoft Edge WebView2…"; Check: NeedsWebView2; Flags: waituntilterminated
#endif
Filename: "{app}\{#MyAppExe}"; Description: "{cm:LaunchProgram,{#MyAppName}}"; Flags: nowait postinstall skipifsilent

[Code]
function WebView2Installed(): Boolean;
var v: String;
begin
  Result := RegQueryStringValue(HKLM, 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', v) and (v <> '') and (v <> '0.0.0.0');
  if not Result then
    Result := RegQueryStringValue(HKCU, 'Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}', 'pv', v) and (v <> '') and (v <> '0.0.0.0');
end;

function NeedsWebView2(): Boolean;
begin
  Result := not WebView2Installed();
end;
