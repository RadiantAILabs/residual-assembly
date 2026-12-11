import archived_rival as a
rival_repeat=lambda r:a.rival(r,r['inc']) if r['unanimous'] and r['unanimous']==r['inc'] else None
