; Windows installer (Inno Setup).  Installs for the current user, so no administrator is needed.
; The program lives in an ordinary folder and unpacks nothing when it starts.
#ifndef Version
  #define Version "0.0.0"
#endif

[Setup]
AppId={{6E0C2C1B-7F0B-4C53-9C1D-4B1F6A0D9E21}
AppName=Foldwright
AppVersion={#Version}
AppPublisher=XenonAlexBoop
AppPublisherURL=https://github.com/XenonAlexBoop/foldwright
DefaultDirName={autopf}\Foldwright
DefaultGroupName=Foldwright
DisableProgramGroupPage=yes
DisableDirPage=auto
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
SetupIconFile=..\foldwright\icon.ico
UninstallDisplayIcon={app}\Foldwright.exe
OutputDir=..\installer
OutputBaseFilename=Foldwright-Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
CloseApplications=force
RestartApplications=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Put a shortcut on the desktop"

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\Foldwright\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Foldwright"; Filename: "{app}\Foldwright.exe"
Name: "{autodesktop}\Foldwright"; Filename: "{app}\Foldwright.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Foldwright.exe"; Description: "Start Foldwright"; Flags: nowait postinstall skipifsilent
Filename: "{app}\Foldwright.exe"; Flags: nowait; Check: Relaunch

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Code]
function Relaunch(): Boolean;           // the app's own update asks to be opened again
begin
  Result := WizardSilent and (ExpandConstant('{param:RELAUNCH|0}') = '1');
end;

function InitializeUninstall(): Boolean;
begin
  Result := True;
  while Result and CheckForMutexes('FoldwrightIsRunning') do
    Result := SuppressibleMsgBox('Foldwright is still open. Close it, then choose Retry.', mbError, MB_RETRYCANCEL, IDCANCEL) = IDRETRY;
end;
