def combine(base, inverse, menu):
    if inverse == base:
        return menu, 'both_carry' if menu == base else 'menu_only'
    if menu == base:
        return inverse, 'inverse_only'
    if inverse == menu:
        return inverse, 'agree'
    return base, 'conflict'
