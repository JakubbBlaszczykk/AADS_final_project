# Notatki do prezentacji: zadanie klasyfikacji (SBA 7(a))

## Slajd 10: Klasyfikacja · dane

Drugi zbiór to dane SBA 7(a) udostępnione w ramach FOIA, stan na 30 września 2026. Jeden wiersz to jeden kredyt udzielony przez prywatny bank i częściowo gwarantowany przez SBA, czyli amerykańską agencję wspierającą małe firmy. Plik ma 42 kolumny i 545 751 kredytów zatwierdzonych w latach fiskalnych 2010–2019.

Zostawiamy kredyty z lat 2010–2016, które są już zamknięte: spłacone w całości albo spisane w straty. Późniejsze lata pomijamy, bo nawet jedna czwarta kredytów jest tam jeszcze spłacana, więc zamknięte kredyty z tych lat to głównie wczesne spłaty i wczesne niewypłacalności.

Zmienna celu: default = 1, jeśli kredyt spisano w straty, 0, jeśli spłacono go w całości. Przewidujemy ją na podstawie tego, co bank wie w momencie zatwierdzenia. Próba do EDA po usunięciu duplikatów i okresów zerowych ma 308 819 wierszy; model bazowy używa 309 234 nieoczyszczonych wierszy.

24,5% kredytów należy do kredytobiorców z więcej niż jednym kredytem, a 96,7% z nich ma ten sam wynik na każdym kredycie. Losowy podział przeniósłby więc wynik z treningu do testu, dlatego dzielimy dane grupami według kredytobiorcy.

## Slajd 11: Klasyfikacja · wyciek informacji

Daty spłaty i spisania w straty oraz kwota spisana są wypełnione dokładnie dla jednej klasy, więc zdradzają odpowiedź. Usuwamy je.

Sprzedaż kredytu na rynku wtórnym następuje po zatwierdzeniu: 9,7% niewypłacalności wśród sprzedanych wobec 6,5% wśród niesprzedanych. Kredyty, w których stan kredytobiorcy różni się od stanu projektu, mają 61% niewypłacalności, prawdopodobnie dlatego, że adres jest aktualizowany podczas windykacji. Obu tych informacji nie używamy.

Najtrudniejszy przypadek to okres kredytowania, TermInMonths. SBA zatwierdza standardowe okresy: 12, 60, 120 miesięcy i tak dalej. Kredyty anulowane, których nigdy nie wypłacono i które zachowały wartość z zatwierdzenia, mają niestandardowy okres w około 10% przypadków, spłacone w 16%, a spisane w straty aż w 90%. Przy standardowym okresie niewypłacalność wynosi 0,75%, przy nietypowym 31,7%.

Nietypowy okres nie jest po prostu liczbą miesięcy do spisania w straty, więc najpewniej nadpisują go późniejsze modyfikacje kredytu albo proces windykacji. Model, który go używa, wygląda dużo lepiej, niż wyglądałby w chwili zatwierdzenia. Dlatego każdy model raportujemy z tą zmienną i bez niej.

## Slajd 12: Klasyfikacja · co pokazują dane

Słupki pokazują odsetek niewypłacalności wśród zamkniętych kredytów według roku zatwierdzenia. W latach 2017–2019 od 13 do 25% kredytów jest wciąż spłacanych, więc ich zamknięte kredyty to nadreprezentacja wczesnych niewypłacalności, a wskaźniki 9–10% nie są porównywalne z resztą.

W naszym zakresie wskaźnik wynosi 6–8%, plus 9,3% dla roku 2010, tuż po kryzysie finansowym. Łącznie niewypłacalnych jest 7,3% kredytów.

Model, który zawsze mówi „nie będzie niewypłacalności”, ma 92,7% trafności i jest bezużyteczny. Dlatego główną miarą jest pole pod krzywą precyzja–czułość, PR-AUC. Model bez żadnej wiedzy uzyskuje w niej wynik równy odsetkowi klasy pozytywnej, czyli 0,073.

## Slajd 13: Klasyfikacja · co pokazują dane

Po lewej 12 podprogramów SBA z co najmniej tysiącem kredytów. SBA Express i Preferred Lenders, czyli trzy czwarte wszystkich kredytów, są w okolicach 6%. Programy społeczne, skierowane do kredytobiorców słabiej obsłużonych przez banki, mają od 14 do 20% niewypłacalności: Community Express i Patriot Express to 2–3 razy więcej niż SBA Express.

Po prawej oprocentowanie: im wyższe, tym większe ryzyko. Poniżej 4,5% niewypłacalność wynosi 3,4%, powyżej 7,5% około 10%. Banki już częściowo wyceniają ryzyko w stopie procentowej.

Poza okresem kredytowania każda pojedyncza cecha jest słaba, V Craméra wynosi najwyżej 0,09. Model musi więc łączyć wiele cech naraz.

## Slajd 14: Klasyfikacja · model bazowy

Model bazowy jest celowo prosty: surowy plik tylko z filtrem zakresu, bez usuwania duplikatów, bez czyszczenia i bez cech kategorycznych.

Pięć zmiennych liczbowych znanych przy zatwierdzeniu, czyli kwotę kredytu, kwotę gwarantowaną przez SBA, oprocentowanie, okres i liczbę miejsc pracy, standaryzujemy i podajemy do regresji logistycznej ze zrównoważonymi wagami klas. Niewypłacalność liczy się więc około 13 razy mocniej niż spłacony kredyt. Próg 0,5 nie jest jeszcze strojony.

Podział 80/20 jest stratyfikowany względem zmiennej celu i grupowany po kredytobiorcy, więc żaden kredytobiorca nie trafia jednocześnie do treningu i testu: 247 tysięcy kredytów do treningu, 62 tysiące do testu. Na części treningowej robimy 5-krotną walidację krzyżową z grupami, żeby sprawdzić stabilność.

Główna miara to PR-AUC, bo niewypłacalności są rzadkie; ROC-AUC podajemy pomocniczo. Punkt odniesienia to brak uczenia: przypisanie każdemu kredytowi prawdopodobieństwa 7,3%.

## Slajd 15: Klasyfikacja · wyniki na zbiorze testowym

Zbiór testowy to 61 868 kredytów, w tym 4 445 niewypłacalnych, nieużywanych przy dopasowaniu modelu.

Z okresem kredytowania model wygląda rozsądnie: PR-AUC 0,27, ROC-AUC 0,80. Bez niego PR-AUC spada do 0,096, czyli tylko trochę powyżej 0,072 modelu bez żadnej wiedzy, a ROC-AUC do 0,60.

Próg 0,5 nie jest strojony: przy zrównoważonych wagach model oznacza jako ryzykowną mniej więcej jedną trzecią wszystkich kredytów. Stąd czułość 77% i 46%, ale precyzja tylko 16% i 9%. Brier score i log loss są gorsze niż dla modelu naiwnego, bo zrównoważone wagi zawyżają prawdopodobieństwa, więc przed użyciem trzeba je skalibrować.

Walidacja krzyżowa daje ten sam obraz z małym rozrzutem: PR-AUC 0,269 ± 0,006 z okresem i 0,096 ± 0,001 bez niego. Podział grupowy działa więc zgodnie z zamierzeniem.

## Slajd 16: Klasyfikacja · kolejne kroki

Wykres pokazuje współczynniki modelu bez okresu kredytowania, na standaryzowanych cechach. Dwie kwoty mają duże współczynniki o przeciwnych znakach: kwota kredytu −1,11, kwota gwarantowana +1,06. Są silnie skorelowane, więc razem działają jak udział gwarancji SBA. Wyższy udział oznacza wyższe ryzyko, tak jak w EDA. Wyższe oprocentowanie to wyższe ryzyko, a liczba miejsc pracy nic nie wnosi.

Kolejne kroki: zastępujemy dwie kwoty udziałem gwarancji i dodajemy cechy kategoryczne z EDA, czyli podprogram, branżę, stan i wiek firmy. Dodajemy też odsetek niewypłacalności danego banku, kodowany wewnątrz foldów walidacji, żeby uniknąć wycieku.

Potem kalibrujemy prawdopodobieństwa i przechodzimy do modeli drzewiastych. Każdy model nadal raportujemy z okresem kredytowania i bez niego.
