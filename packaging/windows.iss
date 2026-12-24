; Windows installer (Inno Setup).  Installs for the current user, so no administrator is needed.
; The program lives in an ordinary folder and unpacks nothing when it starts.
;
; Every version keeps its libraries in a folder of its own, _internal-<version>.  An update puts the
; new folder beside the old one, swaps Foldwright.exe last, and only then clears the old folder away.
; Until the swap the old version is whole, so an update that stops half way leaves a working program.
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
CloseApplications=no
RestartApplications=no
ChangesAssociations=yes

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"

[Messages]
StatusExtractFiles=Installing Foldwright. After an update it opens again by itself.

[Tasks]
Name: "desktopicon"; Description: "Put a shortcut on the desktop"

[Files]
Source: "..\dist\Foldwright\*"; DestDir: "{app}"; Excludes: "\Foldwright.exe"; Flags: recursesubdirs ignoreversion
Source: "..\dist\Foldwright\Foldwright.exe"; DestDir: "{app}"; Flags: ignoreversion; BeforeInstall: SetOldAside

[Icons]
Name: "{autoprograms}\Foldwright"; Filename: "{app}\Foldwright.exe"
Name: "{autodesktop}\Foldwright"; Filename: "{app}\Foldwright.exe"; Tasks: desktopicon

[Registry]
; Double-clicking a saved drawing opens it (for this user only).
Root: HKA; Subkey: "Software\Classes\.foldwright"; ValueType: string; ValueData: "Foldwright.Drawing"; Flags: uninsdeletevalue
Root: HKA; Subkey: "Software\Classes\Foldwright.Drawing"; ValueType: string; ValueData: "Foldwright drawing"; Flags: uninsdeletekey
Root: HKA; Subkey: "Software\Classes\Foldwright.Drawing\DefaultIcon"; ValueType: string; ValueData: "{app}\Foldwright.exe,0"
Root: HKA; Subkey: "Software\Classes\Foldwright.Drawing\shell\open\command"; ValueType: string; ValueData: """{app}\Foldwright.exe"" ""%1"""

[Run]
Filename: "{app}\Foldwright.exe"; Description: "Start Foldwright"; Flags: nowait postinstall skipifsilent
Filename: "{app}\Foldwright.exe"; Flags: nowait; Check: Relaunch

[UninstallDelete]
Type: filesandordirs; Name: "{app}\_internal*"
Type: files; Name: "{app}\Foldwright-old-*.exe"

[Code]
var
  Aside: String;                        // where the old Foldwright.exe waits until the new one is in
  Done: Boolean;

function Relaunch(): Boolean;           // the app's own update asks to be opened again
begin
  Result := WizardSilent and (ExpandConstant('{param:RELAUNCH|0}') = '1');
end;

procedure CloseApp(Patience: Integer);  // wait for it to close by itself, then close it
var
  I, Code: Integer;
begin
  for I := 1 to Patience * 5 do
    if CheckForMutexes('FoldwrightIsRunning') then Sleep(200);
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /IM Foldwright.exe', '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if not WizardSilent then
    if CheckForMutexes('FoldwrightIsRunning') then
      if MsgBox('Foldwright is open. Save your drawing, then choose OK and Setup will close it.', mbInformation, MB_OKCANCEL) <> IDOK then begin
        Result := 'Foldwright is still open. Nothing was changed.';
        exit;
      end;
  if WizardSilent then CloseApp(5) else CloseApp(0);
end;

procedure SetOldAside();                // a program file in use can't be replaced, but it can be renamed
var
  Exe, Name: String;
  I: Integer;
begin
  Exe := ExpandConstant('{app}\Foldwright.exe');
  if (Aside <> '') or not FileExists(Exe) then exit;
  CloseApp(0);                          // someone may have opened it again meanwhile
  I := 1;
  repeat
    Name := ExpandConstant('{app}\Foldwright-old-') + IntToStr(I) + '.exe';
    DeleteFile(Name);
    I := I + 1;
  until not FileExists(Name) or (I > 99);
  if RenameFile(Exe, Name) then Aside := Name;
end;

procedure ClearOld();                   // what is still in use stays, and goes with the next update
var
  F: TFindRec;
  Dir: String;
begin
  Dir := ExpandConstant('{app}\');
  if FindFirst(Dir + '*', F) then
  try
    repeat
      if (Pos('_internal', F.Name) = 1) and (F.Name <> '_internal-{#Version}') then
        DelTree(Dir + F.Name, True, True, True)
      else if (Pos('Foldwright-old-', F.Name) = 1) or ((Pos('is-', F.Name) = 1) and (ExtractFileExt(F.Name) = '.tmp')) then
        DeleteFile(Dir + F.Name);
    until not FindNext(F);
  finally
    FindClose(F);
  end;
end;

procedure CurStepChanged(Step: TSetupStep);
begin
  if Step = ssPostInstall then begin
    Done := True;
    ClearOld();
  end;
end;

procedure DeinitializeSetup();          // stopped half way: put the old program back
var
  Exe: String;
  Code: Integer;
begin
  if Done or (Aside = '') then exit;
  Exe := ExpandConstant('{app}\Foldwright.exe');
  if not FileExists(Exe) then RenameFile(Aside, Exe);
  if Relaunch() then Exec(Exe, '', '', SW_SHOW, ewNoWait, Code);
end;

function InitializeUninstall(): Boolean;
begin
  Result := True;
  while Result and CheckForMutexes('FoldwrightIsRunning') do
    Result := SuppressibleMsgBox('Foldwright is still open. Close it, then choose Retry.', mbError, MB_RETRYCANCEL, IDCANCEL) = IDRETRY;
end;
