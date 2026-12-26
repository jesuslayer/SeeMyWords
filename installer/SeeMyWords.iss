; Installer for SeeMyWords (Inno Setup 6.3 or newer). Built by tools/construir.py:
;   ISCC /DAppVersion=x.y.z /DBundle=<PyInstaller folder> /O<output> SeeMyWords.iss
; Per user, no administrator. Never touches %USERPROFILE%\SeeMyWords (signs, settings, recordings).
#ifndef AppVersion
  #error Build with tools/construir.py (AppVersion comes from version.py)
#endif
#ifndef Bundle
  #error Build with tools/construir.py
#endif

#ifdef TestBuild
  ; for install tests only: another app for Windows, so it never touches a real installation
  #define AppName "SeeMyWords Test"
  #define AppGuid "{{B41F0C92-6A7D-4E15-9C83-D2A5F8E01B37}"
#else
  #define AppName "SeeMyWords"
  ; never change this: it is how an update finds the installed app
  #define AppGuid "{{7C2E4B1A-9D53-4F6E-A8B2-3E51C90D7F64}"
#endif

[Setup]
AppId={#AppGuid}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=SeeMyWords project
AppPublisherURL=https://github.com/jesuslayer/SeeMyWords
AppSupportURL=https://github.com/jesuslayer/SeeMyWords/issues
AppUpdatesURL=https://github.com/jesuslayer/SeeMyWords/releases
VersionInfoVersion={#AppVersion}
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\{#AppName}
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableWelcomePage=no
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.18362
AppMutex=SeeMyWordsRunning
CloseApplications=yes
RestartApplications=no
LicenseFile=..\LICENSE
OutputBaseFilename=SeeMyWords-Setup
SetupIconFile=..\icon.ico
UninstallDisplayIcon={app}\SeeMyWords.exe
UninstallDisplayName={#AppName}
#ifdef Sign
  ; optional code signing (see tools/construir.py); changes nothing else
  SignTool=smw
  SignedUninstaller=yes
#endif
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"; InfoBeforeFile: "info_en.txt"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"; InfoBeforeFile: "info_es.txt"

[Messages]
en.ConfirmUninstall=Remove %1?%n%nYour signs, settings and recordings in the SeeMyWords folder of your user folder will NOT be deleted.
es.ConfirmUninstall=¿Quitar %1?%n%nTus señas, ajustes y grabaciones de la carpeta SeeMyWords de tu usuario NO se borrarán.

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[InstallDelete]
; files of the previous version (the folder only holds the program)
Type: filesandordirs; Name: "{app}\_internal"
Type: filesandordirs; Name: "{app}\THIRD_PARTY_LICENSES"

[Files]
Source: "{#Bundle}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{userprograms}\{#AppName}"; Filename: "{app}\SeeMyWords.exe"; AppUserModelID: "SeeMyWords.SeeMyWords"
Name: "{userdesktop}\{#AppName}"; Filename: "{app}\SeeMyWords.exe"; AppUserModelID: "SeeMyWords.SeeMyWords"; Tasks: desktopicon

[Run]
Filename: "{app}\SeeMyWords.exe"; Description: "{cm:LaunchProgram,SeeMyWords}"; Flags: nowait postinstall skipifsilent
