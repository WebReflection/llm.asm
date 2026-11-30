// ============================================================================
// util.s -- string and memory helpers of the platform (AAPCS64, leaf code).
// ============================================================================

        .text
        .global k_strlen, k_streq, k_strcaseeq, k_atou, k_atox, k_memcpy, k_memset, k_memeq

// x0 = s -> x0 = length. Clobbers x9, x10.
k_strlen:
        mov     x9, x0
        mov     x0, #0
1:      ldrb    w10, [x9, x0]
        cbz     w10, 2f
        add     x0, x0, #1
        b       1b
2:      ret

// x0, x1 = strings -> x0 = 1 if equal. Clobbers x9, x10.
k_streq:
1:      ldrb    w9, [x0], #1
        ldrb    w10, [x1], #1
        cmp     w9, w10
        b.ne    2f
        cbnz    w9, 1b
        mov     x0, #1
        ret
2:      mov     x0, #0
        ret

// as k_streq, ASCII letters compared without case. Clobbers x9-x12.
k_strcaseeq:
1:      ldrb    w9, [x0], #1
        ldrb    w10, [x1], #1
        sub     w11, w9, #'A'
        cmp     w11, #25
        add     w12, w9, #32
        csel    w9, w12, w9, ls
        sub     w11, w10, #'A'
        cmp     w11, #25
        add     w12, w10, #32
        csel    w10, w12, w10, ls
        cmp     w9, w10
        b.ne    2f
        cbnz    w9, 1b
        mov     x0, #1
        ret
2:      mov     x0, #0
        ret

// x0 = decimal string -> x0 = value, x1 = first unparsed byte. Clobbers x9-x11.
k_atou:
        mov     x9, x0
        mov     x0, #0
        mov     x11, #10
1:      ldrb    w10, [x9]
        sub     w10, w10, #'0'
        cmp     w10, #9
        b.hi    2f
        madd    x0, x0, x11, x10
        add     x9, x9, #1
        b       1b
2:      mov     x1, x9
        ret

// x0 = hex string (optional 0x) -> x0 = value, x1 = first unparsed byte.
// Clobbers x9-x11.
k_atox:
        mov     x9, x0
        mov     x0, #0
        ldrb    w10, [x9]
        cmp     w10, #'0'
        b.ne    1f
        ldrb    w10, [x9, #1]
        orr     w10, w10, #0x20
        cmp     w10, #'x'
        b.ne    1f
        add     x9, x9, #2
1:      ldrb    w10, [x9]
        sub     w11, w10, #'0'
        cmp     w11, #9
        b.ls    2f
        orr     w10, w10, #0x20
        sub     w11, w10, #'a'
        cmp     w11, #5
        b.hi    3f
        add     w11, w11, #10
2:      orr     x0, x11, x0, lsl #4
        add     x9, x9, #1
        b       1b
3:      mov     x1, x9
        ret

// k_memcpy(x0 = dst, x1 = src, x2 = n). Returns dst + n. Clobbers x1-x3, x9.
k_memcpy:
1:      cmp     x2, #8
        b.lo    2f
        ldr     x9, [x1], #8
        str     x9, [x0], #8
        sub     x2, x2, #8
        b       1b
2:      cbz     x2, 3f
        ldrb    w9, [x1], #1
        strb    w9, [x0], #1
        sub     x2, x2, #1
        b       2b
3:      ret

// k_memset(x0 = dst, w1 = byte, x2 = n). Clobbers x0, x2, x9.
k_memset:
        and     x9, x1, #0xFF
        mov     x10, #0x0101010101010101
        mul     x9, x9, x10
1:      cmp     x2, #64
        b.lo    2f
        stp     x9, x9, [x0]
        stp     x9, x9, [x0, #16]
        stp     x9, x9, [x0, #32]
        stp     x9, x9, [x0, #48]
        add     x0, x0, #64
        sub     x2, x2, #64
        b       1b
2:      cbz     x2, 3f
        strb    w9, [x0], #1
        sub     x2, x2, #1
        b       2b
3:      ret

// k_memeq(x0, x1, x2 = n) -> x0 = 1 if equal. Clobbers x1-x3, x9, x10.
k_memeq:
1:      cbz     x2, 2f
        ldrb    w9, [x0], #1
        ldrb    w10, [x1], #1
        sub     x2, x2, #1
        cmp     w9, w10
        b.eq    1b
        mov     x0, #0
        ret
2:      mov     x0, #1
        ret
