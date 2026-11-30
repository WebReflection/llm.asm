// ============================================================================
// hv.inc -- records shared by vmbus.s and the VMBus device drivers
// ============================================================================

// --- an offered channel (vmbus_find) ---
.equ    OF_TYPE,        0               // interface type GUID
.equ    OF_INSTANCE,    16              // instance GUID
.equ    OF_RELID,       32              // the host's id of the channel
.equ    OF_CONN,        36              // connection id for HvSignalEvent
.equ    OF_DEDICATED,   40              // 1: the channel has its own connection id
.equ    OF_SUB,         44              // sub-channel index, 0 for a primary channel
.equ    OF_SIZE,        48

// --- an open channel (vmbus_open) ---
.equ    CH_OUT,         0               // ring to the host: header page
.equ    CH_OUT_SIZE,    8               // bytes of its data area
.equ    CH_OUT_W,       16              // write index
.equ    CH_IN,          24              // ring from the host
.equ    CH_IN_SIZE,     32
.equ    CH_IN_R,        40              // read index
.equ    CH_CUR,         48              // length of the packet vmbus_peek returned
.equ    CH_RELID,       56
.equ    CH_SIG,         64              // connection id signalled
.equ    CH_DEDICATED,   72
.equ    CH_SIZE,        80

// --- VMBus packet types ---
.equ    PKT_INBAND,     6
.equ    PKT_XFER_PAGES, 7
.equ    PKT_GPA_DIRECT, 9
.equ    PKT_COMP,       11
