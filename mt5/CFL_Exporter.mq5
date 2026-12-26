//+------------------------------------------------------------------+
//| CFL_Exporter — Service: ส่งข้อมูลจาก MT5 ไปให้ Computational Finance Lab
//|
//| เขียนไฟล์ลง MQL5\Files (Python อ่านจากโฟลเดอร์นี้):
//|   cfl_<SYMBOL>_M15.csv  แท่ง M15 ย้อนหลัง (เวลา server) + spread ของแต่ละแท่ง — ทุก InpBarsEverySec
//|   cfl_quotes.csv        bid/ask ล่าสุดทุกคู่ + เวลา GMT                       — ทุก InpQuotesEverySec
//|
//| อ่านอย่างเดียว: ไม่ส่ง order ไม่แตะ position ใดๆ
//| ชื่อ symbol ที่โบรกมี suffix (XAUUSDm, EURUSD.r) จะถูกหาให้อัตโนมัติ แต่ไฟล์ใช้ชื่อมาตรฐาน
//+------------------------------------------------------------------+
#property service
#property copyright "Computational Finance Lab"
#property version   "1.00"

input string InpSymbols         = "XAUUSD,EURUSD,GBPUSD,USDJPY,AUDUSD";
input int    InpBars            = 60000;   // จำนวนแท่ง M15 (~2.5 ปี)
input int    InpBarsEverySec    = 60;
input int    InpQuotesEverySec  = 5;
input int    InpHistoryBars     = 0;       // >0 = ตอนเริ่ม export history ยาวครั้งเดียว → cfl_<SYM>_M15_hist.csv (เช่น 700000 ≈ 20 ปี)

string g_base[];
string g_sym[];

string ResolveSymbol(const string base)
  {
   if(SymbolInfoInteger(base, SYMBOL_EXIST))
     {
      SymbolSelect(base, true);
      return base;
     }
   int total = SymbolsTotal(false);
   for(int i = 0; i < total; i++)
     {
      string s = SymbolName(i, false);
      if(StringFind(s, base) == 0)
        {
         SymbolSelect(s, true);
         return s;
        }
     }
   return "";
  }

void ExportBars(const string base, const string sym, const int bars = 0, const string suffix = "")
  {
   MqlRates r[];
   ArraySetAsSeries(r, false);
   int n = CopyRates(sym, PERIOD_M15, 0, bars > 0 ? bars : InpBars, r);
   if(n <= 0)
     {
      PrintFormat("CFL: CopyRates %s failed (err %d) — เปิดกราฟ %s M15 ครั้งหนึ่งให้ MT5 โหลด history", sym, GetLastError(), sym);
      return;
     }
   int digits = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
   double pt = SymbolInfoDouble(sym, SYMBOL_POINT);
   string tmp = "cfl_" + base + "_M15" + suffix + ".tmp";
   int h = FileOpen(tmp, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
     {
      PrintFormat("CFL: open %s failed (err %d)", tmp, GetLastError());
      return;
     }
   FileWriteString(h, "time,open,high,low,close,tick_volume,spread,point\n");
   string pts = DoubleToString(pt, 10);
   for(int i = 0; i < n; i++)
      FileWriteString(h, StringFormat("%s,%s,%s,%s,%s,%I64d,%d,%s\n",
                      TimeToString(r[i].time, TIME_DATE | TIME_MINUTES),
                      DoubleToString(r[i].open, digits), DoubleToString(r[i].high, digits),
                      DoubleToString(r[i].low, digits), DoubleToString(r[i].close, digits),
                      r[i].tick_volume, r[i].spread, pts));
   FileClose(h);
   FileMove(tmp, 0, "cfl_" + base + "_M15" + suffix + ".csv", FILE_REWRITE);
   if(suffix != "")
      PrintFormat("CFL: history %s %d แท่ง ตั้งแต่ %s", base, n, TimeToString(r[0].time, TIME_DATE));
  }

void ExportQuotes()
  {
   int h = FileOpen("cfl_quotes.tmp", FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
      return;
   FileWriteString(h, "symbol,broker_symbol,bid,ask,gmt_unix,server_time,account_server\n");
   string server = AccountInfoString(ACCOUNT_SERVER);
   for(int i = 0; i < ArraySize(g_base); i++)
     {
      if(g_sym[i] == "")
         continue;
      MqlTick t;
      if(!SymbolInfoTick(g_sym[i], t))
         continue;
      int digits = (int)SymbolInfoInteger(g_sym[i], SYMBOL_DIGITS);
      FileWriteString(h, StringFormat("%s,%s,%s,%s,%I64d,%s,%s\n", g_base[i], g_sym[i],
                      DoubleToString(t.bid, digits), DoubleToString(t.ask, digits),
                      (long)TimeGMT(), TimeToString(TimeTradeServer(), TIME_DATE | TIME_SECONDS), server));
     }
   FileClose(h);
   FileMove("cfl_quotes.tmp", 0, "cfl_quotes.csv", FILE_REWRITE);
  }

void OnStart()
  {
   StringSplit(InpSymbols, ',', g_base);
   ArrayResize(g_sym, ArraySize(g_base));
   for(int i = 0; i < ArraySize(g_base); i++)
     {
      StringTrimLeft(g_base[i]);
      StringTrimRight(g_base[i]);
      g_sym[i] = ResolveSymbol(g_base[i]);
      PrintFormat("CFL: %s -> %s", g_base[i], g_sym[i] == "" ? "(ไม่พบในโบรกนี้)" : g_sym[i]);
     }
   PrintFormat("CFL: server GMT offset = %+.1f h", (double)(TimeTradeServer() - TimeGMT()) / 3600.0);
   if(InpHistoryBars > 0)
      for(int i = 0; i < ArraySize(g_base); i++)
         if(g_sym[i] != "")
            ExportBars(g_base[i], g_sym[i], InpHistoryBars, "_hist");

   datetime last_bars = 0;
   while(!IsStopped())
     {
      ExportQuotes();
      if(TimeLocal() - last_bars >= InpBarsEverySec)
        {
         for(int i = 0; i < ArraySize(g_base); i++)
            if(g_sym[i] != "")
               ExportBars(g_base[i], g_sym[i]);
         last_bars = TimeLocal();
        }
      Sleep(InpQuotesEverySec * 1000);
     }
  }
//+------------------------------------------------------------------+
