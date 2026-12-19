"""Source of truth for the SYNTHETIC support knowledge base.

Three fictional products. Every fact that the golden set asks about lives here,
so the generator can render it into manuals, wiki pages and tickets, and the
golden-set builder can point at the exact documents that contain it.

Nothing in this file is real customer data. See README "Scope and data".
"""

PRODUCTS = {
    "nethub-r7": {
        "name": "NetHub R7", "sku": "XR-700-A", "category": "Wi-Fi 6 router",
        "risk_tier": "standard", "warranty_months": 24,
    },
    "dockpro-3": {
        "name": "DockPro 3", "sku": "XD-220-B", "category": "USB-C laptop dock",
        "risk_tier": "firmware-critical", "warranty_months": 36,
    },
    "printjet-p40": {
        "name": "PrintJet P40", "sku": "PJ-40-C", "category": "duplex laser printer",
        "risk_tier": "standard", "warranty_months": 12,
    },
}

# Error codes. `meaning` is the current (latest revision) meaning.
# `meaning_by_rev` overrides the meaning in older revisions (this is how we
# plant a real conflict between revisions).
ERROR_CODES = [
    {
        "code": "E-4071", "product": "nethub-r7",
        "meaning": "WAN link down: no response from the ISP modem on port WAN1.",
        "key": "WAN link down",
        "fix": [
            "Check the Ethernet cable in port WAN1 and reseat both ends.",
            "Power-cycle the ISP modem for 30 seconds.",
            "If the fault persists, set WAN MTU to 1492 under Advanced > WAN.",
        ],
        "ticket_fix": "Reseated the WAN cable and power-cycled the modem. Set WAN MTU to 1492 under Advanced > WAN and the link is stable now.",
        "ticket_key": "1492",
        "symptoms": [
            "router internet light blinking red, code 4071",
            "nethub shows e-4071 and no internet but wifi works",
            "4071 error on my router after the power cut",
        ],
    },
    {
        "code": "E-4102", "product": "nethub-r7",
        "meaning": "Firmware signature mismatch: the firmware image failed verification.",
        "key": "signature mismatch",
        "fix": [
            "Download the firmware again from the official support portal.",
            "Do not flash firmware from third-party sources.",
            "Retry the upgrade from Admin > Firmware.",
        ],
        "ticket_fix": "Downloaded the firmware again from the official portal and retried the upgrade. Error cleared.",
        "ticket_key": "official portal",
        "symptoms": [
            "firmware upgrade fails with e-4102",
            "update says signature mismatch 4102, what now",
        ],
    },
    {
        "code": "E-4190", "product": "nethub-r7",
        "meaning": "Overheating: internal temperature above 70 C. The router reduces performance.",
        "key": "above 70 C",
        "fix": [
            "Make sure the vents are clear and the unit has 10 cm of space.",
            "Move the router away from heat sources.",
            "If the fault persists after 30 minutes, escalate to L2 for a hardware check.",
        ],
        "ticket_fix": "Moved the router to an open shelf. Temperature is normal and the error cleared.",
        "ticket_key": "open shelf",
        "symptoms": [
            "router is very hot and shows e-4190",
            "4190 overheating, router keeps slowing down",
        ],
    },
    {
        "code": "E-2210", "product": "dockpro-3",
        "meaning": "USB-C power budget exceeded: connected devices draw more than the 65 W limit.",
        "meaning_by_rev": {"dockpro-3-revA": "Display output lost on HDMI port 2."},
        "key": "power budget",
        "fix": [
            "Disconnect the highest-draw device, such as an external SSD or a monitor powered over USB.",
            "Use the 100 W charger supplied with the dock.",
            "Restart the dock after reconnecting the devices.",
        ],
        "ticket_fix": "Customer had an external SSD and a monitor on USB power. Moved the SSD to its own power supply; error cleared.",
        "ticket_key": "own power supply",
        "symptoms": [
            "dock light amber, e2210 and laptop not charging",
            "dockpro 3 error 2210 after I plugged in my ssd",
        ],
    },
    {
        "code": "E-2305", "product": "dockpro-3",
        "meaning": "Display handshake failed on the DisplayPort output.",
        "key": "handshake failed",
        "fix": [
            "Reseat the display cable at both ends.",
            "Set the monitor input to DisplayPort 1.4 mode.",
            "If the code returns, escalate to L2.",
        ],
        "ticket_fix": "Reseated the DisplayPort cable and set the monitor to DP 1.4 mode. No more handshake errors.",
        "ticket_key": "DP 1.4",
        "symptoms": [
            "external monitor black screen, e2305 on the dock",
            "2305 displayport handshake failed",
        ],
    },
    {
        "code": "E-2411", "product": "dockpro-3",
        "meaning": "Firmware update interrupted: the dock is in recovery mode.",
        "key": "recovery mode",
        "fix": [
            "Do not unplug the dock or its power supply.",
            "Follow the recovery procedure in section 8.3 with the DockPro Support Tool.",
            "If recovery fails twice, escalate to L2 with the serial number.",
        ],
        "ticket_fix": "Dock was unplugged during a firmware update. Ran the recovery procedure from the support tool; dock is working again.",
        "ticket_key": "recovery procedure",
        "symptoms": [
            "dock stuck after firmware update, code 2411",
            "e-2411 dock blinking, update got interrupted",
        ],
    },
    {
        "code": "E-6003", "product": "printjet-p40",
        "meaning": "Paper jam in the duplexer unit.",
        "key": "duplexer",
        "fix": [
            "Open the rear door and remove any sheet visible in the duplexer.",
            "Close the door and print a test page.",
            "Check the duplexer rollers for debris.",
        ],
        "ticket_fix": "Removed a torn sheet from the duplexer and printed a test page. Fixed.",
        "ticket_key": "torn sheet",
        "symptoms": [
            "printjet paper jam e6003 but no paper visible",
            "duplex jam code 6003 every time I print double sided",
        ],
    },
    {
        "code": "E-6120", "product": "printjet-p40",
        "meaning": "Toner cartridge not recognised.",
        "key": "not recognised",
        "fix": [
            "Reseat the toner cartridge.",
            "Check the chip contacts for dust.",
            "Use an OEM cartridge. Third-party cartridges can trigger this code.",
        ],
        "ticket_fix": "Customer had a refilled cartridge. Replaced it with an OEM cartridge and the error cleared.",
        "ticket_key": "OEM cartridge",
        "symptoms": [
            "printjet says toner not recognised, e6120 after refill",
            "6120 cartridge error on my new toner",
        ],
    },
    {
        "code": "E-6555", "product": "printjet-p40",
        "meaning": "Fuser temperature fault. Power off the printer before continuing.",
        "key": "fuser temperature",
        "fix": [
            "Power off the printer and wait 30 minutes.",
            "Power it on. If E-6555 returns, stop using the printer.",
            "Escalate to L2 for a fuser replacement under warranty.",
        ],
        "ticket_fix": "Power-cycled the printer but the code came back. Escalated to L2 and the fuser was replaced under warranty.",
        "ticket_key": "fuser was replaced",
        "symptoms": [
            "printjet e-6555 and the printer smells hot",
            "code 6555 fuser fault right after startup",
        ],
    },
]

# Per-product facts used in the manuals and wiki.
FACTS = {
    "nethub-r7": {
        "specs": "The NetHub R7 has 1 WAN port, 4 gigabit LAN ports, Wi-Fi 6 on 2.4 and 5 GHz, and 2 USB 3.0 ports.",
        "reset_seconds": {"nethub-r7-revA": 10, "nethub-r7-revB": 15, "legacy": 10},
        "firmware_steps": [
            "Download the firmware from the official support portal.",
            "Open Admin > Firmware in the web interface.",
            "Upload the file and click Install.",
            "Do not power off during the update, which takes about 5 minutes.",
        ],
        "setup": [
            "Connect the modem to port WAN1 with an Ethernet cable.",
            "Connect your computer to any LAN port.",
            "Open the setup page at 192.168.1.1 and follow the wizard.",
            "Set a Wi-Fi name and password when prompted.",
        ],
        "ports_doc": "Ports: WAN1, LAN1 to LAN4, USB 3.0 x2, power.",
        "known_issue": "KI-88: WAN link may drop after firmware 3.2 on some ISP modems. Workaround: set WAN MTU to 1492.",
    },
    "dockpro-3": {
        "specs": "The DockPro 3 has a USB-C host port with 100 W power delivery, 2 HDMI 2.0 ports, 1 DisplayPort 1.4 port, and 3 USB-A ports.",
        "firmware_steps_revA": [
            "Install the DockPro Support Tool on Windows or macOS.",
            "Connect the dock to the laptop and select Update Firmware.",
            "Do not disconnect the dock during the update.",
        ],
        "firmware_steps_revB": [
            "Install the DockPro Support Tool on Windows or macOS.",
            "Keep the laptop on the 100 W charger during the update.",
            "Select Update Firmware and wait for the success message.",
        ],
        "setup": [
            "Connect the dock to the laptop with the USB-C cable.",
            "Connect the power supply to the dock.",
            "Connect your monitors and peripherals.",
        ],
        "recovery": [
            "Connect the dock to a laptop running the DockPro Support Tool.",
            "Select Recover and wait for the process to finish.",
            "Recovery takes about 10 minutes. Do not disconnect the dock.",
        ],
        "known_issue": "KI-12: Monitors on DisplayPort may show a handshake error after sleep. Workaround: reseat the DisplayPort cable.",
    },
    "printjet-p40": {
        "specs": "The PrintJet P40 prints 40 pages per minute, has automatic duplex printing, and offers USB, Ethernet and Wi-Fi connections.",
        "reset": "Hold the Cancel and OK buttons together for 5 seconds to restore factory settings.",
        "setup": [
            "Unpack the printer and remove the packing tape.",
            "Load paper into the tray.",
            "Connect to your Wi-Fi network from the control panel.",
        ],
        "known_issue": "KI-31: Duplex jams are more frequent with paper heavier than 120 gsm. Use the recommended paper weight.",
    },
}

# Service manual (restricted). Only engineers may see it.
SERVICE_CODE = "CAL-7-SERVICE-1184"

# Wiki topics per product: (slug_suffix, title, access_tier)
WIKI_TOPICS = [
    ("setup", "first-time setup", "public"),
    ("firmware", "firmware update procedure", "public"),
    ("connectivity", "connectivity troubleshooting", "public"),
    ("warranty", "warranty and returns policy", "public"),
    ("faq", "frequently asked questions", "public"),
    ("escalation", "escalation policy", "internal"),
    ("known-issues", "known issues", "internal"),
]
