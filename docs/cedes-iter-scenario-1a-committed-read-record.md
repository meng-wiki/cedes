# Scenario_1a：已提交 DINA 源码的一次只读

按 `docs/cedes-iter-scenario-1a-committed-plan.md` 第 2、3 节。只读，没有改求解器，没有跑放电。

## P0

- 记录分支从 `638818b22c4f65fa74c2b2a9ef1fb856d4c3d17e` 拉出。`359d74cd8c1f05480682b3305a0250088d60f9a8` 是祖先。加这份记录之前，`git diff --stat 359d74c HEAD -- cedes tests tools` 为空。
- 没有跑 15MA 或 1a，没有动 `runs/`，没有动 `DINA_ROOT`。上一份记录里的 `DINA_ROOT` HEAD 是 `d68cd639a023b72ace304207c086747aa0fe6711`。

## 第 2 节输出

分支、HEAD 与方案一致，`status --porcelain` 为空。注释行在行尾标了 `← 注释`：源码行首（去掉空白后）是 `!`，或第 1 列是 `c`/`C`/`*`。共标出 64 行。

```
standalone-workflow
ce65c8485f13950c39109fe85b46673c328c2808
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/a_dina.f:5:!> If tt<tt_kavin there is a call equil to simulate the one time DINA modeling with    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/a_dina.f:67:!              i_con=3    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/a_dina.f:77:           !tt_kavin=3500.d0    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/a_dina.f:78:           tt_kavin = tt_kavin_c
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/a_dina.f:150:      if(ih_imas.eq.3)tt_kavin=-1.
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/a_dina.f:404:      if(kpr.eq.1)print *,' tt==tt_kavin=',tt,tt_kavin
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/a_dina.f:418: 	call equil()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/a_dina.f:465:    	ntay=ntay+1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/a_dina.f:468:!	ntay=ntay+1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/add.f:50:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/add.f:82:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/add.f:113:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/add.f:146:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/add.f:179:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/add.f:966:	if(p_e1.le.1.e-5)go to 1 
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/add.f:2210:      write(99,'(A,I6,A,I6)') 'kzref=',kzref,' krref=',krref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/add.f:2425:      write(97,'(a,i6)') 'kzref=', kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/add.f:2426:      write(97,'(a,i6)') 'krref=', krref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/atsv_kav.f:61:      if(LZN(1,m).eq.IZ) go to 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/atsv_kav.f:178:      IF(U.EQ.0.) GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/atsv_kav.f:181:      GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/atsv_kav.f:484:      if(Te(i) .lt. TB(j+1,m)) go to 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/break_new.f:2568:	if(err.gt.1.d-4.and.int.le.50)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:179:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:180:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:234:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:235:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:270:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:271:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:430:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:431:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:486:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:487:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:533:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/brz.f:534:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ddunew0.f:98:      data k_sauter_last_ntay /-999999/
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ddunew0.f:335:            k_sauter_last_ntay=ntay
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/disr.f:443:        print*,'ntay=',ntay
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/disr.f:565:        print*,'ntay=',ntay
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/disr.f:818:        print*,'ntay=',ntay
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/disr.f:1099:        print*,'ntay=',ntay
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/disr.f:1246:        print*,'ntay=',ntay
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/dop_imp_new.f:912:c        print*,'from dop ntay=',ntay    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:698:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:704:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:710:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:716:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:722:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:728:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:758:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:763:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:768:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:773:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:778:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/elem_i.f:783:	goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:15:      if(k.eq.2) go to 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:71:      if((y-ya)*(y-yb).lt.0.) go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:77:      if((y-ya)*(y-yb).lt.0.) go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:83:      if((y-ya)*(y-yb).lt.0.) go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:86:      go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:89:      go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:92:      go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:95:      go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:111:      go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:124:      go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:125:   10 if((y-ya)*(y-yb).lt.0.) go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:133:      if(abs(p1p2).lt.zero) go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:136:      if(abs(p2p3).lt.zero) go to 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:138:      if(abs(p1p3).lt.zero) go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:147:      if (iabs(k23+k34).eq.2) go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/fit.f:167:      go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/gen.f:911:	ntay=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/gen.f:916:	ntay=ntay+1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/gr_psi_d_pc.f:29:	ntay=ntay+1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/green_br_N.f:198:	    go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/map.f:789:         if(err.gt.1.e-5.and.it_int.le.10)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_dina_imas33.f:2:!> call equil according to tt_kavin value the DINA modeling of one time step is    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:5:	subroutine equil()                                                     
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:240:		key_equil=3
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:251:!              i_con=3    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:262:      print *,'[KZREF-TRACE] init block entry: kzref=',kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:327:      print *,'[KZREF-TRACE] after anglep_kav: kzref=',kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:329:      print *,'[KZREF-TRACE] after angl_p: kzref=',kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:333:      print *,'[KZREF-TRACE] after ONE2: kzref=',kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:338:      print *,'[KZREF-TRACE] after cur_prof: kzref=',kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:389:      print *,'[KZREF-TRACE] after TOK_new: kzref=',kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:402:      print *,'[KZREF-TRACE] after probefield: kzref=',kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:407:      print *,'[KZREF-TRACE] after gen: kzref=',kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:416:      print *,'[KZREF-TRACE] after time_step: kzref=',kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:421:      print *,'[INIT] equil_c end init: kzref=',kzref,' krref=',krref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:429:!	ntay=ntay+1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:431:c	if(ntay.gt.5)ntay=5    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:682:     *  ' kzref=',kzref,' krref=',krref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:684:	key_equil=0   
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:695:      print *,'[BC-TRANS] kzref=',kzref,' krref=',krref,
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:698:	go to 1001
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:705:1001  continue
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:730:	if(i_en2.gt.1) go to 2323
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:761:      write(98,*) '[BC-DIAG] brad=',brad,' bvert=',bvert
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:762:      write(98,*) '[BC-DIAG] kzref=',kzref,' krref=',krref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:763:      write(98,*) '[BC-DIAG] key_equil=',key_equil
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:859:	next2=next_in
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:902:        print *,'[GS-ITER] niter=',niter,' kzref=',kzref,
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:903:     *    ' krref=',krref,' omega=',omega
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:907:	call ptoke1()                                                          
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:930:	if(it1.ne.0.and.niter.lt.200)go to 1      
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1000:	call ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1015:	if(it1.ne.0.and.niter.lt.100)go to 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1063:           kzref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1064:           krref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1077:	ntay=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1219:2323	continue
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1236:           kzref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1237:           krref=2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1238:!           krref=1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1259:       call ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1266:        kzref=kz_help
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1267:        krref=kr_help
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1314:!	ntay=ntay+1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1317:c!!!	if(ntay.ge.20)ntay=20       ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1427:	kzref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1428:	krref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1430:c      brad=0.d0                                                         ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1431:c      bvert=0.d0                                                          ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1442:!	   kzref=0                                                                 ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1444:	   brad=brad*0.95d0                               
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1445:	   bvert=bvert*0.95d0                             
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1447:!	   brad=0.                                                                 ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1476:c	   brad=0.d0                                                         ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1477:c	   bvert=0.d0                                                          ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1505:	   pkzref=kzref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1506:	   pkrref=krref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1581:!	if(kpr.eq.1)print *,' call ptoke1=============='                          ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1599:	call ptoke1()    
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1905:           	kzref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1906:           	krref=4
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1913:	call ptoke1()                                                          
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1930:           	kzref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1931:           	krref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1932:   	     call ptoke1()       
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1939:            brad=0.d0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1940:            bvert=0.d0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1944:           	kzref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1945:           	krref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1954:	call ptoke1()                                                          
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1969:         kzref=kz_help
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:1970:         krref=kr_help 
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:2248:c!!!	if(tt.lt.t_end)go to 2323                                              ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:2619:	kzref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:2620:	krref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:2621:      print *,'[INIT] read_data_c: kzref=',kzref,' krref=',krref
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:2666:	i_con=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:3151:	      call ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:3155:	      if(it1.eq.1)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:3221:	      call ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:3225:	   if(it1.eq.1)go to 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:3417:		    call ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav.f:3500:		 call ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:72:c     k_force_vctrl=1 时, 在 equil2 内每次 ptoke1 前强制 kzref=1, krref=0    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:208:!              i_con=3    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:213:      if(i_en.gt.1)goto 2323
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:257:	ntay=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:418:       goto 2323
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:616:        ntay=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:670:	if(tt.gt.2000.)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:671:c	if(tt.gt.1000.)go to 1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:679:	   if(tt.ge.tt_1)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:707:	if(kpr.eq.1)print *,' call ptoke1=============='
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:714:	call ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:748:	if(it1.ne.0)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:759:       kzref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:760:        krref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:789:           kzref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:790:           krref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:857:c	if(int.eq.1)go to 1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:862:c        ntay=ntay_h    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:866:c        kzref=0    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1047:2323	continue
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1093:           kzref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1094:           krref=2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1095:!           krref=1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1116:       call ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1123:        kzref=kz_help
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1124:        krref=kr_help
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1197:c        if(kpr.eq.1)print*,'ntay=',ntay    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1271:!	ntay=ntay+1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1399:c	   kzref=0    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1407:	   krref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1537:!      kzref=0	    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1538:!      krref=0	    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1616:	if(kpr.eq.1)print *,' call ptoke1 i_bound',i_bound
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1621:c     ---- 强制垂直钉扎: 每次 ptoke1 前重置 kzref=1/krref=0/zref ----    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1624:        kzref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1625:        krref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1634:	call ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1657:c! 	   kzref=0    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1658:c!c	   krref=0    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1659:c	   kzref=0    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1660:c	   krref=0    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1661:	brad=0.
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1662:	bvert=0.
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1730:!      kzref=3    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1734:      kzref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1735:      krref=2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1751:!      kzref=0	    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1752:!      krref=0	    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1802:!      kzref=0    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1803:!      krref=0    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1992:           	kzref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:1993:           	krref=4
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2000:	call ptoke1()                                                          
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2018:           	kzref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2019:           	krref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2020:   	     call ptoke1()       
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2027:            brad=0.d0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2028:            bvert=0.d0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2032:           	kzref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2033:           	krref=1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2042:	call ptoke1()                                                          
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2057:         kzref=kz_help
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2058:         krref=kr_help 
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2313:c	if(tt.lt.t_end)go to 2323    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2319:!!!	if(tt.lt.100.e3.or.tpl.gt.tpl_end)go to 2323    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2324:!!!	go to 2323    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav2.f:2366:!	ntay=ntay+1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:194:!              i_con=3    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:199:      if(i_en.gt.1)goto 2323
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:241:	ntay=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:302:		call ptoke1()                                                          
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:363:      kzref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:364:      krref=0
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:458:2323	continue
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:613:	if(kpr.eq.1)print *,' call ptoke1 i_bound',i_bound
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:623:	call ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:637:	brad=0.
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:638:	bvert=0.
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:826:!!!	if(tt.lt.100.e3.or.tpl.gt.tpl_end)go to 2323    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:831:!!!	go to 2323    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/n_matlab_kav3.f:873:!	ntay=ntay+1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ndop1_new2_400.f:776:	   if(int.gt.100)go to 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ndop1_new2_400.f:777:	   go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ndop1_new2_400.f:949:	go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ndop1_new2_400.f:1122:	if(err.gt.1.e-3)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ndop1_new2_400.f:1124:c!!!	if(errp.gt.1.e-3)go to 1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ndop1_new2_400.f:1293:	go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ndop1_new2_400.f:4291:	if(errp.gt.1.e-5.and.it_int.lt.10)go to 1         
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ndop1_new2_400.f:4292:	if(err.gt.1.e-5.and.it_int.lt.10)go to 1        
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/ndop_4.f:377:	if(ind(j).eq.1)go to 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1:	subroutine ptoke1()
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:355:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:356:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:413:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:414:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:580:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:581:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:635:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:636:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:665:	if(abs(brad).gt.5.e-2)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:666:	if(abs(bvert).gt.5.e-2)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1111:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1112:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1155:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1156:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1577:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1597:c	if(k.lt.3)go to 1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1621:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1622:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1691:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1692:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1759:c!!!	brad=-psi_z    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1760:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1837:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:1933:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2011:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2105:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2190:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2191:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2260:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2261:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2408:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2409:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2520:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2521:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2576:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:2577:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:5150:	ntay=ntay+1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:6544:	brad=brad+brad_p
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:6545:	bvert=bvert+bvert_p
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:6579:c       if(dabs(brad_f)+dabs(bvert_f).gt.5.e-8)go to 1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:6590:       if(k.lt.4)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:6729:	brad=-psi_z
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:6730:	bvert=-psi_r
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:6750:c       if(dabs(brad_f)+dabs(bvert_f).gt.5.e-8)go to 1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:7103:	if(dabs(psi_lim(i-1)).gt.5.d11)goto 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:7104:	if(dabs(psi_lim(i)).gt.5.d11)goto 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/neq0_sep_lim_32.f:7149:      if(dabs(psep_2-psep2).gt.1.d-5*pmag.and.i_int.le.5)go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/pers2.f:7:      IF(T.LT.1.D-10) GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/pers2.f:48:      IF(T.LT.1.d-10) GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/pp0.f:67:1001	CONTINUE
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/pp0.f:393:      IF(DE1.GT.EPS) GO TO 1001
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/pp0.f:399:      IF(DE2.GT.EPS) GO TO 1001
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/progonu.f:229:      IF(abs(DEL).GT.EPS)GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/sh1_N2.f:360:        if(kpr.eq.1)print*,'ntay=',ntay
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/sh_d3d.f:2129:            go to 2           
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:619:        IF ((PATH-1) * (PATH-2) * (PATH-4) .NE. 0)  GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:632:   1    IF ((PATH-2) * (PATH-3) * (PATH-4) * (PATH-5) .NE. 0)  GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:754:            GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:780:          GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:813:            IF (VI.GE.VJ)  GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:866:          IF (NEXT(VS).LT.0)  GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:895:   4      GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:925:            IF (LAST(VI).GT.0)  GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:927:              GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:1048:   5          GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:1374:        IF ((PATH-1) * (PATH-4) * (PATH-5) .NE. 0)  GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:1389:        IF ((PATH-1) * (PATH-2) * (PATH-5) * (PATH-6) .NE. 0)  GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:1563:              IF (QM.LT.VJ)  GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:1873:          IF (C(I).NE.I)  GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:1979:        IF (I .NE. 0) GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:2180: 1        IF(P(I) .GE. NEWJ) GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:2182:            GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:2524:        IF (I .NE. 0) GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:2654:          IF (C(I).NE.I)  GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:2719:      IF ((PATH-1) * (PATH-2) * (PATH-4) .NE. 0) GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:2732: 1    IF ((PATH-2) * (PATH-3) * (PATH-4) * (PATH-5) .NE. 0)  GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:2776:          GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/solver.f:2802:        GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/spline.f:59:	go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/spline.f:317:      goto 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/svd2.f:173:	if ( abs( (abs(rv1(l))+anorm)-anorm ).lt.1.d-10) go to 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/svd2.f:176:c	if ((abs(rv1(l))+anorm).eq.anorm) go to 2    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/svd2.f:178:c	if ((abs(w(nm))+anorm).eq.anorm) go to 1    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/svd2.f:179:	if ( abs( (abs(w(nm))+anorm)-anorm).lt.1.d-10) go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/victor_imp_new1_H.f:1496:	    go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/victor_imp_new1_H.f:1578:	    go to 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/write_jetto.f:69:       	ntay=ntay+1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/write_jetto.f:246:       	ntay=ntay+1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/write_jetto.f:312:       	ntay=ntay+1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/write_jetto.f:412:	ntay=ntay+1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/zca_tsp.f:867:	IF(abs(VPULL0-VPULL).GT.1.E-3*abs(VPULL) )GO TO 1
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/zu0_w.f:194:	if(keps.eq.1) GO TO 2
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/zu0_w.f:282:c      print*,'!!! ntay=',ntay    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/zu0_w.f:457:c      print*,'ntay=',ntay    ← 注释
/home/nkuai/data/workarea/DINA-IMAS-standalone-workflow/src/scenario/zyb0_0.f:64:	go to 1
===== GREP2 =====
416:      if(tt.le.tt_kavin)then
417-      omega=1.d0
418- 	call equil()
419- 	else
420-      if(ih_imas.eq.4.and.i_en.eq.1)then
421-      k_ener_h=k_ener
422-!      k_ener=0    ← 注释
423- 	omega=0.5d0
424- 	call equil3()
425-      k_ener=k_ener_h
426- 	end if
427- 	if(k_jetto.eq.1)k_ener=0
428- 	omega=0.33d0
429- 	call equil2()
430- 	end if
431-
432-       if(ih_imas.eq.4)t_end=0.
433-
434-	if(kpr.eq.1)print*,'!!!ih_imas k_jetto',ih_imas,k_jetto
435-	if(kpr.eq.1)print*,'!!!tt tay t_end',tt,tay,t_end
436- 	
437-      if(tt.gt.t_end+tay)then 	
438-c  i_fil=0  old case without reconstruction....    ← 注释
439-	call separ_coor()                                                
440-	call separ_coor2()                                                
441-      call get_gaps()
442-      i_en3=i_en3+1
443-      end if
444- 
445- 
446-      
447-      if(i_gaps.eq.1)then
448-      
449-         if(i_en3.eq.1)then
450-         open (unit=1,file='gaps.dat',form='formatted')
451-          apr2='tt[s]	gap1[m]	gap2[m]	gap3[m]	gap4[m]	gap5[m]	gap6[m]'
452-          write (1,*)apr2
453-         end if
454-         if(i_en3.gt.1)then
455-         open (unit=1,file='gaps.dat',access='append',form='formatted')
456-         end if
457-         
458-         
459-      write (1,*)tt*1.e-3,(gaps(i)*1.e-2,i=1,n_ga)
460-      close(1)
461-      
462-      end if
463-      
464-      
465-    	ntay=ntay+1
466-	tt=tt+tay
467-
468-!	ntay=ntay+1    ← 注释
469-!	tt=tt+tay    ← 注释
470-
```

## 907 行进 `ptoke1` 时的四个量

定不下来。这次输出给不出 `kzref`、`krref`、`brad`、`bvert` 在 907 行的值。

`a_dina.f` 465 行的范围能定下来：第二段 grep 里 `if(tt.le.tt_kavin)then` 的 `end if` 在 430 行，`ntay=ntay+1` 在 465 行，不在这个 `if` 里面。它是否在 1.2 s 之前每次都执行，还要看主循环是否走到 465；`tt_kavin` 本身定不下来，78 行是 `tt_kavin = tt_kavin_c`，`tt_kavin_c` 不在输出里。

定不下来的是这两条：

1. **1425 行在第一次进 907 之前到不到。** 698 行 `go to 1001`，705 行是标号 `1001`，730 行 `if(i_en2.gt.1) go to 2323`，907 行的 `call ptoke1()` 在这条跳转和 1219 行的 `2323` 之间。1427–1428 行的 `kzref=0`、`krref=0` 在 `2323` 之后。`i_en2` 的赋值不在第 2 节的 grep 里，所以到 730 行时 `i_en2` 是否大于 1、907 的切换段进不进、1425 到不到，输出定不下来。
2. **别的文件也改这几个量，执行顺序读不出。** 已提交语句（不是注释）包括 `n_matlab_kav2.f` 759–760 行 `kzref=0`、`krref=0`，1624–1625 行 `kzref=1`、`krref=0`，1661–1662 行 `brad=0.`、`bvert=0.`；`n_matlab_kav3.f` 363–364 行 `kzref=0`、`krref=0`，637–638 行 `brad=0.`、`bvert=0.`；`brz.f` 179–180 行以及 `neq0_sep_lim_32.f` 多处 `brad=-psi_z`、`bvert=-psi_r`；`neq0_sep_lim_32.f` 6544–6545 行 `brad=brad+brad_p`、`bvert=bvert+bvert_p`。这些子程序和 `equil`（`n_matlab_kav.f` 第 5 行）谁先谁后，输出里没有。

`n_matlab_kav.f` 2619–2620 行有 `kzref=1`、`krref=1`，但读不出它是不是 907 之前最后一次赋值。

## 第 3 节

落在 **X**。

原文：`go to 1001` 不进 851–1077 行的切换段；或者 465 行的执行范围、1425 是否可达，从输出定不下来；或者别的文件也改这几个量，执行顺序读不出。读不出。不改代码。输出原样记下，指明是哪一条定不下来。本片不做第二次读，下一份方案只针对那一条。

这里 465 行的范围已经能从第二段 grep 看出来。定不下来、因而落在 X 的是后两条：1425 是否在触发前可达（`i_en2` 不在这次输出里），以及别的文件对 `kzref`、`krref`、`brad`、`bvert` 的赋值谁在 907 之前执行。没有按这个判定改求解器。
