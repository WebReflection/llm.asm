/* link.ld -- bare-metal image: ELF at address 0, flattened to PE32+ (pe.s). */
OUTPUT_FORMAT("elf64-littleaarch64")
ENTRY(efi_entry)
SECTIONS
{
        . = 0;
        .pehdr : { KEEP(*(.pehdr)) }
        . = ALIGN(0x1000);
        _text = .;
        .text : { *(.text .text.*) }
        . = ALIGN(0x1000);
        _etext = .;
        _data = .;
        .data : { *(.rodata .rodata.*) *(.data .data.*) *(.got .got.plt) }
        .dynamic : { *(.dynamic) }
        .dynsym : { *(.dynsym) }
        .dynstr : { *(.dynstr) }
        .hash : { *(.hash) }
        .gnu.hash : { *(.gnu.hash) }
        .rela.dyn : { _rela = .; *(.rela .rela.*) _erela = .; }
        . = ALIGN(0x1000);
        _edata = .;
        .bss : { *(.bss .bss.*) *(COMMON) }
        . = ALIGN(0x1000);
        _end = .;
        /DISCARD/ : { *(.note .note.*) *(.comment) *(.eh_frame) *(.interp) }

        _pe_text_rva   = ABSOLUTE(_text);
        _pe_text_size  = ABSOLUTE(_etext - _text);
        _pe_data_rva   = ABSOLUTE(_data);
        _pe_data_fsize = ABSOLUTE(_edata - _data);
        _pe_data_vsize = ABSOLUTE(_end - _data);
        _pe_image_size = ABSOLUTE(_end);
        _pe_entry      = ABSOLUTE(efi_entry);
}
