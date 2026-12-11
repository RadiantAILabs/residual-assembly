def rival(row,parent):
    if not row['views']: return None
    alt=[next(l for l in rank if l!=parent) for rank,gap in row['views']]
    return alt[0] if len(set(alt))==1 else None
